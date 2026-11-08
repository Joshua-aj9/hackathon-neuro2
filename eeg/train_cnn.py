#!/usr/bin/env python
"""P1 time-domain EEGNet and shrinkage-LDA evaluation on real BNCI2015-013 data.

    .\\gpu_1_work\\.venv312\\Scripts\\python.exe eeg\\train_cnn.py

Evaluation is leave-one-subject-out with a second training-side subject reserved
for early stopping, calibration and threshold selection. Preprocessing and z-score
normalisation are fitted without each held-out test subject. Raw files/cache stay
under gpu_1_work/data; P5 handover files are written under data/processed.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             confusion_matrix, roc_auc_score)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import data_alt as D  # noqa: E402
import models_cnn as M  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", default=str(REPO / "gpu_1_work" / "data"),
                   help="P1 raw/cache directory (default: gpu_1_work/data)")
    p.add_argument("--subjects", default="1,2,3,4,5,6")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-epochs", type=int, default=120)
    p.add_argument("--patience", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--prepare-data-only", action="store_true",
                   help="download/preprocess data and write labels/epochs, then exit before training")
    return p.parse_args(argv)


def _auc(y, score):
    return float(roc_auc_score(y, score)) if len(np.unique(y)) > 1 else float("nan")


def best_threshold(y, prob):
    """Select a balanced-accuracy threshold on the validation subject only."""
    candidates = np.unique(np.r_[np.quantile(prob, np.linspace(0.01, 0.99, 99)), 0.5])
    scored = [(balanced_accuracy_score(y, prob >= t), -abs(t - 0.5), float(t))
              for t in candidates]
    return max(scored)[2]


def binary_summary(y, prob, threshold=0.5):
    y = np.asarray(y, dtype=np.int64)
    prob = np.asarray(prob, dtype=np.float64)
    pred = prob >= threshold
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, pred, labels=[0, 1]).ravel())
    sensitivity = tp / (tp + fn) if tp + fn else float("nan")
    specificity = tn / (tn + fp) if tn + fp else float("nan")
    both = len(np.unique(y)) > 1
    return {
        "n": int(len(y)), "error_prevalence": float(y.mean()),
        "threshold": float(threshold),
        "balanced_accuracy": float((sensitivity + specificity) / 2),
        "auroc": _auc(y, prob),
        "pr_auc": float(average_precision_score(y, prob)) if both else float("nan"),
        "sensitivity": float(sensitivity), "specificity": float(specificity),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def chosen_threshold_summary(y, prob, thresholds):
    y = np.asarray(y, dtype=np.int64)
    prob, thresholds = np.asarray(prob), np.asarray(thresholds)
    pred = prob >= thresholds
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, pred, labels=[0, 1]).ravel())
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    return {"threshold_source": "each fold's training-side validation subject",
            "balanced_accuracy": float((sens + spec) / 2), "sensitivity": float(sens),
            "specificity": float(spec), "confusion_matrix":
            {"tn": tn, "fp": fp, "fn": fn, "tp": tp}}


def event_counts_by_subject_session(es):
    counts = {}
    for subject in sorted(np.unique(es.subject).astype(int).tolist()):
        key = f"s{subject:02d}"
        counts[key] = {}
        subject_mask = es.subject == subject
        for session in sorted(np.unique(es.session[subject_mask]).tolist()):
            mask = subject_mask & (es.session == session)
            counts[key][session] = {
                "n": int(mask.sum()), "correct": int((es.y[mask] == 0).sum()),
                "error": int((es.y[mask] == 1).sum()),
            }
    return counts


def source_sampling_rate(es):
    per_subject = es.notes.get("per_subject", {})
    values = {float(value.get("source_sfreq_hz", 512.0)) for value in per_subject.values()}
    if len(values) != 1:
        raise ValueError(f"source sampling rate differs across subjects: {sorted(values)}")
    return values.pop()


def fit_calibration(model, X_val, y_val):
    val_score = model.decision(X_val)
    calibrator = M.PlattCalibrator().fit(val_score, y_val)
    val_prob = calibrator.predict(val_score)
    return calibrator, best_threshold(y_val, val_prob), val_score


def run_loso(es, args):
    folds = D.loso_folds(np.unique(es.subject), seed=D.SPLIT_SPEC["seed"])
    collected = {"eegnet": [], "shrinkage_lda": [], "majority": []}
    fold_reports = []
    for fold in folds:
        tr = np.isin(es.subject, fold["train"])
        va = es.subject == fold["val"]
        te = es.subject == fold["test"]
        normaliser = M.Standardiser().fit(es.X[tr])
        x_train, x_val, x_test = (normaliser.transform(es.X[mask]) for mask in (tr, va, te))
        y_train, y_val, y_test = es.y[tr], es.y[va], es.y[te]
        qmax = float(np.quantile(np.abs(x_train).max(axis=(1, 2)), 0.995))
        quality = (np.isfinite(x_test).all(axis=(1, 2)) &
                   (np.abs(np.nan_to_num(x_test)).max(axis=(1, 2)) <= qmax))
        print(f"[train_cnn] fold test={fold['test']} val={fold['val']} "
              f"train={fold['train']} n={len(y_train)}/{len(y_val)}/{len(y_test)}",
              flush=True)

        model = M.EEGNetTrainer(seed=args.seed, device=args.device,
                                max_epochs=args.max_epochs, patience=args.patience,
                                batch_size=args.batch_size, verbose=args.verbose)
        started = time.perf_counter()
        model.fit(x_train, y_train, x_val, y_val)
        calibrator, threshold, val_score = fit_calibration(model, x_val, y_val)
        test_started = time.perf_counter()
        test_score = model.decision(x_test)
        if args.device == "cuda":
            torch.cuda.synchronize()
        latency = (time.perf_counter() - test_started) * 1000 / len(y_test)
        test_prob = calibrator.predict(test_score)
        collected["eegnet"].append({"y": y_test.copy(), "prob": test_prob,
                                    "threshold": np.full(len(y_test), threshold),
                                    "subject": es.subject[te].copy(), "event_id": es.event_id[te].copy(),
                                    "quality": quality, "latency_ms": latency})
        val_auc = _auc(y_val, val_score)
        fold_reports.append({**fold, "n_train": int(tr.sum()), "n_validation": int(va.sum()),
                             "n_test": int(te.sum()), "val_auroc": val_auc,
                             "test_auroc": _auc(y_test, test_score),
                             "validation_threshold": threshold,
                             "best_epoch": model.best_epoch,
                             "fit_seconds": time.perf_counter() - started,
                             "test_latency_ms_per_epoch": latency,
                             "test_quality_ok": int(quality.sum())})

        lda = M.ShrinkageLDA().fit(es.X[tr], y_train)
        lda_cal, lda_threshold, lda_val_score = fit_calibration(lda, es.X[va], y_val)
        lda_started = time.perf_counter()
        lda_score = lda.decision(es.X[te])
        lda_latency = (time.perf_counter() - lda_started) * 1000 / len(y_test)
        collected["shrinkage_lda"].append({"y": y_test.copy(), "prob": lda_cal.predict(lda_score),
                                           "threshold": np.full(len(y_test), lda_threshold),
                                           "subject": es.subject[te].copy(),
                                           "event_id": es.event_id[te].copy(), "quality": quality,
                                           "latency_ms": lda_latency})
        prevalence = float(y_train.mean())
        collected["majority"].append({"y": y_test.copy(),
                                      "prob": np.full(len(y_test), prevalence),
                                      "threshold": np.full(len(y_test), 0.5),
                                      "subject": es.subject[te].copy(),
                                      "event_id": es.event_id[te].copy(), "quality": quality,
                                      "latency_ms": 0.0})
        fold_reports[-1].update({
            "validation_auroc_shrinkage_lda": _auc(y_val, lda_val_score),
            "threshold_shrinkage_lda": lda_threshold,
            "eegnet_validation_summary": binary_summary(y_val, calibrator.predict(val_score), threshold),
        })
        print(f"  EEGNet val AUROC={val_auc:.3f}; test AUROC={_auc(y_test, test_score):.3f}; "
              f"val threshold={threshold:.3f}; best epoch={model.best_epoch}", flush=True)

    results = {}
    for name, parts in collected.items():
        results[name] = {key: np.concatenate([part[key] if isinstance(part[key], np.ndarray)
                                               else np.full(len(part["y"]), part[key])
                                               for part in parts])
                         for key in ("y", "prob", "threshold", "subject", "event_id", "quality")}
        results[name]["latency_ms"] = np.asarray([part["latency_ms"] for part in parts
                                                  for _ in range(len(part["y"]))], dtype=float)
    return results, fold_reports


def export_final(es, args):
    """Train final EEGNet on five subjects; reserve one subject for calibration."""
    subjects = sorted(np.unique(es.subject).astype(int).tolist())
    calibration_subject = int(np.random.default_rng(D.SPLIT_SPEC["seed"]).permutation(subjects)[0])
    tr, va = es.subject != calibration_subject, es.subject == calibration_subject
    normaliser = M.Standardiser().fit(es.X[tr])
    x_train, x_val = normaliser.transform(es.X[tr]), normaliser.transform(es.X[va])
    model = M.EEGNetTrainer(seed=args.seed, device=args.device, max_epochs=args.max_epochs,
                            patience=args.patience, batch_size=args.batch_size,
                            verbose=args.verbose).fit(x_train, es.y[tr], x_val, es.y[va])
    calibrator, threshold, _ = fit_calibration(model, x_val, es.y[va])
    qmax = float(np.quantile(np.abs(x_train).max(axis=(1, 2)), 0.995))
    cfg = es.cfg
    anti_alias = D.anti_alias_report(cfg, source_sampling_rate(es))
    input_spec = {"ch_names": list(es.ch_names), "sfreq": es.sfreq,
                  "n_times": int(es.X.shape[2]), "units": D.UNITS,
                  "tmin_s": cfg.tmin, "tmax_s": cfg.tmax,
                  "preprocessing_version": D.PREPROC_VERSION,
                  "preproc": asdict(cfg), "anti_alias": anti_alias}
    meta = {
        "format": "neural-critic/eeg_cnn/v1", "source": "eeg_cnn",
        "model_type": "EEGNet", "model_version": "eeg_cnn_eegnet_v1",
        "dataset": D.DATASET, "license": D.LICENSE,
        "label_map": {"0": "correct cursor movement (raw TYP 5/10)",
                      "1": "erroneous cursor movement (raw TYP 6/9)"},
        "train_subjects": [int(s) for s in subjects if s != calibration_subject],
        "calibration_subject": calibration_subject,
        "input": input_spec, "threshold_val_opt": threshold,
        "standardisation": "per-channel z-score; means/stds fitted on train subjects only",
        "confidence_definition": "2*|calibrated probability - 0.5|; 0 when quality_ok is false",
        "quality": {"rule": "all finite and max absolute training-z-score <= max_abs_z",
                    "max_abs_z": qmax},
        "split_spec": D.SPLIT_SPEC,
        "caveat": "Cursor-observation ErrP only; not validated on reading code/math or AI errors.",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": args.seed, "torch": torch.__version__,
        "best_epoch": model.best_epoch,
    }
    checkpoint = {**meta, "arch": model.net.arch,
                  "state_dict": {key: value.detach().cpu() for key, value in model.net.state_dict().items()},
                  "standardiser": normaliser.state(), "platt": calibrator.state()}
    model_path = REPO / "models" / "eeg_cnn.pt"
    metadata_path = REPO / "models" / "cnn_metadata.json"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, model_path)
    metadata_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return model_path, meta


def write_handover(es, results, report_latency, metadata):
    reports = REPO / "reports"
    processed = REPO / "data" / "processed"
    reports.mkdir(parents=True, exist_ok=True)
    processed.mkdir(parents=True, exist_ok=True)
    cnn = results["eegnet"]
    tmin_ms, tmax_ms = round(es.cfg.tmin * 1000), round(es.cfg.tmax * 1000)
    lines = []
    for i, event_id in enumerate(cnn["event_id"]):
        p, ok = float(cnn["prob"][i]), bool(cnn["quality"][i])
        lines.append(json.dumps({
            "event_id": str(event_id), "source": "eeg_cnn",
            "prob_perceived_problem": round(p, 6),
            "confidence": round(2 * abs(p - 0.5), 6) if ok else 0.0,
            "quality_ok": ok, "model_version": "eeg_cnn_eegnet_v1_loso",
            "epoch_start_ms_from_event": tmin_ms, "epoch_end_ms_from_event": tmax_ms,
            "inference_latency_ms": round(float(cnn["latency_ms"][i]), 4),
            "is_live": False,
        }))
    (reports / "preds_cnn.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    write_dataset_files(es, processed)
    joined_predictions = write_predictions_with_targets(
        reports / "preds_cnn.jsonl", processed / "labels.csv",
        reports / "preds_cnn_with_targets.csv")
    return {"predictions": str(reports / "preds_cnn.jsonl"),
            "predictions_with_targets": str(joined_predictions),
            "labels": str(processed / "labels.csv"), "epochs": str(processed / "epochs.npz"),
            "note": "Local-only derived EEG files; dataset licence CC BY-NC-ND 4.0."}


def write_predictions_with_targets(predictions_path, labels_path, output_path):
    """Create a review-friendly CSV joining held-out scores to ground-truth labels.

    The model predictions remain label-free JSONL for P5. This separate evaluation
    export joins on event_id only after inference and uses the report's 0.5 threshold.
    """
    with open(labels_path, newline="", encoding="utf-8") as f:
        labels = {row["event_id"]: (row["subject_id"], int(row["label"]))
                  for row in csv.DictReader(f)}
    predictions = []
    with open(predictions_path, encoding="utf-8") as f:
        predictions = [json.loads(line) for line in f if line.strip()]
    prediction_ids = {row["event_id"] for row in predictions}
    if prediction_ids != set(labels):
        missing = len(set(labels) - prediction_ids)
        extra = len(prediction_ids - set(labels))
        raise ValueError(f"prediction/label event IDs differ (missing={missing}, extra={extra})")

    fields = ["event_id", "subject_id", "y_true", "true_label", "prob_perceived_problem",
              "threshold", "y_pred", "predicted_label", "confidence", "quality_ok",
              "model_version", "inference_latency_ms", "is_live"]
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for prediction in predictions:
            event_id = prediction["event_id"]
            subject_id, y_true = labels[event_id]
            probability = float(prediction["prob_perceived_problem"])
            y_pred = int(probability >= 0.5)
            writer.writerow({
                "event_id": event_id, "subject_id": subject_id,
                "y_true": y_true, "true_label": "error" if y_true else "correct",
                "prob_perceived_problem": probability, "threshold": 0.5,
                "y_pred": y_pred, "predicted_label": "error" if y_pred else "correct",
                "confidence": prediction["confidence"], "quality_ok": prediction["quality_ok"],
                "model_version": prediction["model_version"],
                "inference_latency_ms": prediction["inference_latency_ms"],
                "is_live": prediction["is_live"],
            })
    return str(output_path)


def write_dataset_files(es, processed=None):
    """Write P5's shared labels and epochs without needing to start model fitting."""
    processed = Path(processed or (REPO / "data" / "processed"))
    processed.mkdir(parents=True, exist_ok=True)
    subject_ids = [f"s{int(s):02d}" for s in es.subject]
    with (processed / "labels.csv").open("w", newline="", encoding="utf-8") as f:
        f.write("event_id,subject_id,label\n")
        f.writelines(f"{event_id},{subject_id},{int(label)}\n"
                     for event_id, subject_id, label in zip(es.event_id, subject_ids, es.y))
    np.savez_compressed(processed / "epochs.npz", X=es.X, y=es.y,
                        subject=np.asarray(subject_ids), trial=es.event_id,
                        session=es.session, run=es.run,
                        ch_names=np.asarray(es.ch_names), sfreq=es.sfreq,
                        source_sfreq=source_sampling_rate(es),
                        units=D.UNITS, preprocessing_version=D.PREPROC_VERSION)
    return {"labels": str(processed / "labels.csv"), "epochs": str(processed / "epochs.npz")}


def main(argv=None):
    args = parse_args(argv)
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable in this Python environment")
    if args.device == "cuda":
        print(f"[train_cnn] using {torch.cuda.get_device_name(0)}", flush=True)
    subjects = [int(value) for value in args.subjects.split(",")]
    cfg = D.PreprocConfig()
    started = time.time()
    print(f"[train_cnn] loading subjects {subjects} from {args.data_dir}", flush=True)
    es = D.load_dataset(subjects, cfg, args.data_dir)
    audit = D.label_audit(es)
    anti_alias = D.anti_alias_report(cfg, source_sampling_rate(es))
    print(f"[train_cnn] data {es.X.shape}, errors={int(es.y.sum())}/{len(es.y)} "
          f"({audit['error_rate_overall']:.3f}); audit difference wave="
          f"{audit.get('difference_wave')}; anti-alias check={anti_alias}", flush=True)
    if args.prepare_data_only:
        handover = write_dataset_files(es)
        data_report = {"dataset": D.DATASET, "license": D.LICENSE, "synthetic": False,
                       "label_audit": audit, "preprocessing": {**asdict(cfg),
                       "version": D.PREPROC_VERSION, "channel_order": list(es.ch_names),
                       "units": D.UNITS, "anti_alias": anti_alias}, "split_spec": D.SPLIT_SPEC,
                       "event_counts_by_subject_session": event_counts_by_subject_session(es),
                       "artifacts": handover,
                       "note": "Prepared only; no model fitting or evaluation was run."}
        (REPO / "reports" / "cnn_data_manifest.json").write_text(
            json.dumps(data_report, indent=2), encoding="utf-8")
        print("[train_cnn] data preparation complete; training was not started", flush=True)
        return data_report
    results, folds = run_loso(es, args)

    model_path, metadata = export_final(es, args)
    import predict_cnn
    predict_cnn.load_model(str(model_path), force_reload=True)
    input_meta = {key: metadata["input"][key]
                  for key in ("ch_names", "sfreq", "units", "preprocessing_version")}
    x_one = np.ascontiguousarray(es.X[:1])
    inference_started = time.perf_counter()
    for _ in range(25):
        predict_cnn.predict_event(x_one, input_meta)
    cpu_or_device_latency = (time.perf_counter() - inference_started) * 1000 / 25
    if args.device == "cuda":
        torch.cuda.synchronize()

    metrics = {}
    for name, result in results.items():
        fixed = binary_summary(result["y"], result["prob"], 0.5)
        validation_threshold = chosen_threshold_summary(result["y"], result["prob"],
                                                        result["threshold"])
        per_subject = {}
        for subject in np.unique(result["subject"]):
            mask = result["subject"] == subject
            per_subject[str(int(subject))] = binary_summary(result["y"][mask],
                                                             result["prob"][mask], 0.5)
        metrics[name] = {"at_0_5": fixed,
                         "at_validation_selected_thresholds": validation_threshold,
                         "per_subject_at_0_5": per_subject,
                         "mean_test_inference_latency_ms_per_epoch":
                         float(np.nanmean(result["latency_ms"]))}

    handover = write_handover(es, results, cpu_or_device_latency, metadata)
    report = {
        "role": "P1 -- time-domain EEG decoder", "synthetic": False,
        "dataset": D.DATASET, "license": D.LICENSE,
        "provenance": "MOABB BNCI2015-013 source MATLAB files; labels decoded from raw EVENT.TYP.",
        "label_map": audit["label_map"], "label_audit": audit,
        "event_counts_by_subject_session": event_counts_by_subject_session(es),
        "preprocessing": {**asdict(cfg), "version": D.PREPROC_VERSION,
                          "channel_order": list(es.ch_names), "units": D.UNITS,
                          "standardisation": "per-channel, training subjects only",
                          "anti_alias": anti_alias},
        "split_spec": D.SPLIT_SPEC, "folds": folds,
        "metrics": metrics, "inference_wrapper_cpu_batch1_ms": cpu_or_device_latency,
        "exported_model": {"checkpoint": str(model_path.relative_to(REPO)),
                            "metadata": "models/cnn_metadata.json",
                            "training_subjects": metadata["train_subjects"],
                            "calibration_subject": metadata["calibration_subject"],
                            "validation_threshold": metadata["threshold_val_opt"]},
        "p5_handover": handover,
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                         "device": args.device,
                         "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None},
        "runtime_s": round(time.time() - started, 1),
        "limitations": ["Only six subjects; per-subject scores are uncertain.",
                        "Model selection, early stopping, calibration and threshold used training-side validation subjects; test subjects were held out.",
                        "Cursor-observation ErrP does not establish transfer to code/math or AI-error detection.",
                        "CC BY-NC-ND source data and derivatives must remain local; do not redistribute."],
    }
    (REPO / "reports" / "cnn_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    markdown = [
        "# P1 EEG decoder report", "",
        f"Dataset: {D.DATASET}; {len(np.unique(es.subject))} subjects, "
        f"{len(es.y)} event epochs; labels 0=correct (raw TYP 5/10), "
        f"1=error (raw TYP 6/9), error prevalence {es.y.mean():.3f}.", "",
        f"Preprocessing: causal 1–10 Hz bandpass on continuous recordings, common average "
        f"reference, then decimation to {es.sfreq:g} Hz; {es.X.shape[1]} channels in the "
        f"saved channel order; {es.X.shape[2]} samples from 0 to <{cfg.tmax:g} s. "
        f"The output Nyquist is {anti_alias['output_nyquist_hz']:g} Hz and the configured "
        f"filter attenuates {anti_alias['attenuation_at_output_nyquist_db']:.2f} dB there; "
        f"the preprocessing guard requires at least {D.MIN_NYQUIST_ATTENUATION_DB:g} dB. "
        "Per-channel standardisation is fitted on training subjects only. The 50/60 Hz "
        "mains band is excluded by the low-pass, so no separate notch was used.", "",
        "Evaluation is six-fold leave-one-subject-out (seed 42). Each fold reserves one "
        "non-test subject for early stopping, Platt calibration, and threshold selection; "
        "no test subject is used for model selection or calibration.", "",
        "| decoder | AUROC | PR-AUC | balanced accuracy (0.5) | sensitivity | specificity | "
        "confusion (TN/FP/FN/TP) | mean latency (ms/event) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, metrics_row in metrics.items():
        m = metrics_row["at_0_5"]
        cm = m["confusion_matrix"]
        markdown.append(f"| {name} | {m['auroc']:.3f} | {m['pr_auc']:.3f} | "
                        f"{m['balanced_accuracy']:.3f} | {m['sensitivity']:.3f} | "
                        f"{m['specificity']:.3f} | {cm['tn']}/{cm['fp']}/{cm['fn']}/{cm['tp']} | "
                        f"{metrics_row['mean_test_inference_latency_ms_per_epoch']:.3f} |")
    markdown += ["", "Probabilities are calibrated on the validation subject in each fold; "
                 "a second table in `cnn_metrics.json` reports results using fold-specific "
                 "validation-selected thresholds. Dataset derivatives are local only under "
                 "CC BY-NC-ND 4.0.", "",
                 "The decoder is trained on observed cursor ErrPs. The scores do not establish "
                 "detection of objective errors, nor transfer to code or math reading."]
    (REPO / "reports" / "cnn_report.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    with (REPO / "reports" / "preds_cnn_lda_baseline.jsonl").open("w", encoding="utf-8") as f:
        # Keep the classical baseline available in the same event-prediction format for audit.
        lda = results["shrinkage_lda"]
        f.writelines(json.dumps({"event_id": str(lda["event_id"][i]), "source": "shrinkage_lda",
                                 "prob_perceived_problem": round(float(lda["prob"][i]), 6),
                                 "confidence": round(2 * abs(float(lda["prob"][i]) - 0.5), 6),
                                 "quality_ok": bool(lda["quality"][i]),
                                 "model_version": "shrinkage_lda_loso_v1",
                                 "epoch_start_ms_from_event": round(cfg.tmin * 1000),
                                 "epoch_end_ms_from_event": round(cfg.tmax * 1000),
                                 "inference_latency_ms": 0.0, "is_live": False}) + "\n"
                     for i in range(len(lda["y"])))
    print(f"[train_cnn] completed in {report['runtime_s']} s; wrote model, metrics, "
          "held-out predictions, labels and shared epochs", flush=True)
    return report


if __name__ == "__main__":
    main()
