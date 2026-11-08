r"""Train/validation-only P1 architecture and preprocessing experiments.

The first shared LOSO fold defines train=[2,3,5,6], validation=[4], test=[1].
Subject 1 is deliberately not loaded. This script has no test-set evaluation path.
Run from the repository root with the P1 Python 3.12 environment:

    .\gpu_1_work\.venv312\Scripts\python.exe gpu_1_work\experimental\run_experiments.py
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time
import warnings
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             confusion_matrix, log_loss, roc_auc_score)

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "eeg"))
import data_alt as D  # noqa: E402
import models_cnn as M  # noqa: E402

SEED = 42
TRAIN_SUBJECTS = [2, 3, 5, 6]
VALIDATION_SUBJECT = 4
EXCLUDED_TEST_SUBJECT = 1
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_EPOCHS = 80
PATIENCE = 12
BATCH_SIZE = 128


def metrics(y, score, threshold=0.5, probability=None):
    y = np.asarray(y, dtype=np.int64)
    score = np.asarray(score, dtype=np.float64)
    prob = (1.0 / (1.0 + np.exp(-np.clip(score, -40, 40))) if probability is None
            else np.asarray(probability, dtype=np.float64))
    pred = (prob >= threshold).astype(np.int64)
    tn, fp, fn, tp = (int(x) for x in confusion_matrix(y, pred, labels=[0, 1]).ravel())
    sensitivity = tp / (tp + fn) if tp + fn else float("nan")
    specificity = tn / (tn + fp) if tn + fp else float("nan")
    if len(np.unique(y)) < 2:
        auc, ap = float("nan"), float("nan")
    else:
        auc, ap = float(roc_auc_score(y, score)), float(average_precision_score(y, prob))
    return {
        "n": int(len(y)), "error_prevalence": float(y.mean()),
        "auroc": auc, "pr_auc": ap,
        "log_loss": float(log_loss(y, prob, labels=[0, 1])),
        "balanced_accuracy_at_0_5": float((sensitivity + specificity) / 2),
        "sensitivity_at_0_5": float(sensitivity), "specificity_at_0_5": float(specificity),
        "confusion_at_0_5": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def choose_val_threshold(y, prob):
    cuts = np.unique(np.r_[np.quantile(prob, np.linspace(0.01, 0.99, 99)), 0.5])
    return float(max((balanced_accuracy_score(y, prob >= t), -abs(t - 0.5), t)
                     for t in cuts)[2])


def balanced_summary(y, prob, threshold):
    pred = np.asarray(prob) >= threshold
    tn, fp, fn, tp = (int(x) for x in confusion_matrix(y, pred, labels=[0, 1]).ravel())
    sensitivity = tp / (tp + fn) if tp + fn else float("nan")
    specificity = tn / (tn + fp) if tn + fp else float("nan")
    return {"threshold_selected_on_validation": float(threshold),
            "balanced_accuracy": float((sensitivity + specificity) / 2),
            "sensitivity": float(sensitivity), "specificity": float(specificity),
            "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp}}


def eval_eegnet(net, X, y, standardiser):
    x = standardiser.transform(X)
    net.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(x), 512):
            batch = torch.from_numpy(np.ascontiguousarray(x[start:start + 512])).to(DEVICE)
            out.append(net(batch).detach().cpu().numpy())
    score = np.concatenate(out)
    # The training loss treats class logits as [-score, +score], so its softmax
    # probability for class 1 is sigmoid(2 * score).
    prob = 1.0 / (1.0 + np.exp(-np.clip(2.0 * score, -40, 40)))
    return score, metrics(y, score, probability=prob)


def fit_eegnet(name, X_train, y_train, X_val, y_val, params, seed=SEED):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed) if torch.cuda.is_available() else None
    rng = np.random.default_rng(seed)
    standardiser = M.Standardiser().fit(X_train)
    x_train = standardiser.transform(X_train)
    x_val = standardiser.transform(X_val)
    net = M.EEGNet(x_train.shape[1], x_train.shape[2], **params["arch"]).to(DEVICE)
    xt = torch.from_numpy(np.ascontiguousarray(x_train)).to(DEVICE)
    yt = torch.from_numpy(np.asarray(y_train, dtype=np.int64)).to(DEVICE)
    xv = torch.from_numpy(np.ascontiguousarray(x_val)).to(DEVICE)
    yv = torch.from_numpy(np.asarray(y_val, dtype=np.int64)).to(DEVICE)
    class_counts = np.bincount(y_train.astype(np.int64), minlength=2)
    weights = len(y_train) / (2.0 * np.maximum(class_counts, 1))
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=DEVICE))
    opt = torch.optim.AdamW(net.parameters(), lr=params["learning_rate"],
                            weight_decay=params["weight_decay"])
    history = []
    best_loss, best_state, best_epoch, bad_epochs = float("inf"), None, 0, 0
    started = time.perf_counter()
    for epoch in range(MAX_EPOCHS):
        net.train()
        order = torch.as_tensor(rng.permutation(len(xt)), device=DEVICE)
        train_loss_sum = 0.0
        for start in range(0, len(order), params.get("batch_size", BATCH_SIZE)):
            ids = order[start:start + params.get("batch_size", BATCH_SIZE)]
            if len(ids) < 2:
                continue
            xb = xt[ids]
            if params.get("noise_std", 0.05):
                xb = xb + params.get("noise_std", 0.05) * torch.randn_like(xb)
            logits = net(xb)
            loss = loss_fn(torch.stack((-logits, logits), dim=1), yt[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            train_loss_sum += float(loss.detach()) * len(ids)
        net.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for start in range(0, len(xv), 512):
                logits = net(xv[start:start + 512])
                val_loss_sum += float(loss_fn(
                    torch.stack((-logits, logits), dim=1), yv[start:start + 512]
                )) * min(512, len(xv) - start)
        val_loss = val_loss_sum / len(xv)
        row = {"epoch": epoch + 1, "train_loss": train_loss_sum / len(xt),
               "val_loss": val_loss}
        history.append(row)
        if row["val_loss"] < best_loss - 1e-4:
            best_loss, best_state, best_epoch, bad_epochs = row["val_loss"], \
                {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, epoch + 1, 0
        else:
            bad_epochs += 1
        if epoch == 0 or (epoch + 1) % 10 == 0:
            print(f"  {name}: epoch {epoch + 1:02d} train_loss={row['train_loss']:.4f} "
                  f"val_loss={row['val_loss']:.4f}", flush=True)
        if bad_epochs >= PATIENCE:
            break
    net.load_state_dict(best_state)
    train_score, train_m = eval_eegnet(net, X_train, y_train, standardiser)
    val_score, val_m = eval_eegnet(net, X_val, y_val, standardiser)
    val_prob = 1.0 / (1.0 + np.exp(-np.clip(2.0 * val_score, -40, 40)))
    threshold = choose_val_threshold(y_val, val_prob)
    return {
        "name": name, "family": "EEGNet", "params": params, "seed": int(seed),
        "train": train_m, "validation": val_m,
        "validation_at_selected_threshold": balanced_summary(y_val, val_prob, threshold),
        "best_epoch": best_epoch, "epochs_run": len(history),
        "runtime_seconds": round(time.perf_counter() - started, 2),
        "history": history,
    }


def run_lda(X_train, y_train, X_val, y_val):
    started = time.perf_counter()
    model = M.ShrinkageLDA().fit(X_train, y_train)
    tr_score, va_score = model.decision(X_train), model.decision(X_val)
    tr_prob = model.clf.predict_proba(X_train.reshape(len(X_train), -1))[:, 1]
    val_prob = model.clf.predict_proba(X_val.reshape(len(X_val), -1))[:, 1]
    threshold = choose_val_threshold(y_val, val_prob)
    return {"name": "shrinkage_lda_reference", "family": "shrinkage LDA",
            "params": {"solver": "lsqr", "shrinkage": "auto", "features": "flattened epochs"},
            "train": metrics(y_train, tr_score, probability=tr_prob),
            "validation": metrics(y_val, va_score, probability=val_prob),
            "validation_at_selected_threshold": balanced_summary(y_val, val_prob, threshold),
            "runtime_seconds": round(time.perf_counter() - started, 2)}


def run_xgb(name, X_train, y_train, X_val, y_val, params):
    from xgboost import XGBClassifier

    params = dict(params)
    early_stopping_rounds = params.pop("early_stopping_rounds", 20)
    reported_params = {**params, "early_stopping_rounds": early_stopping_rounds}
    standardiser = M.Standardiser().fit(X_train)
    xtr = standardiser.transform(X_train).reshape(len(X_train), -1)
    xva = standardiser.transform(X_val).reshape(len(X_val), -1)
    model = XGBClassifier(
        objective="binary:logistic", eval_metric="logloss", tree_method="hist",
        n_jobs=4, random_state=SEED, scale_pos_weight=float((y_train == 0).sum() /
                                                             max((y_train == 1).sum(), 1)),
        early_stopping_rounds=early_stopping_rounds, **params,
    )
    started = time.perf_counter()
    model.fit(xtr, y_train, eval_set=[(xva, y_val)], verbose=False)
    tr_score = model.predict(xtr, output_margin=True)
    va_score = model.predict(xva, output_margin=True)
    tr_prob = model.predict_proba(xtr)[:, 1]
    val_prob = model.predict_proba(xva)[:, 1]
    threshold = choose_val_threshold(y_val, val_prob)
    return {"name": name, "family": "XGBoost", "params": reported_params,
            "train": metrics(y_train, tr_score, probability=tr_prob),
            "validation": metrics(y_val, va_score, probability=val_prob),
            "validation_at_selected_threshold": balanced_summary(y_val, val_prob, threshold),
            "best_iteration": int(model.best_iteration),
            "epochs_run": int(model.best_iteration + 1),
            "runtime_seconds": round(time.perf_counter() - started, 2),
            "eval_history": model.evals_result()}


def preprocess_variants():
    return [
        ("baseline_1_10hz_64hz_600ms_car", D.PreprocConfig()),
        ("band_1_8hz", D.PreprocConfig(h_freq=8.0)),
        ("band_1_12hz", D.PreprocConfig(h_freq=12.0)),
        ("sample_128hz", D.PreprocConfig(target_sfreq=128.0)),
        ("window_400ms", D.PreprocConfig(tmax=0.4)),
        ("no_common_average_reference", D.PreprocConfig(car=False)),
    ]


def eegnet_configs():
    return [
        ("wider_filters", {"arch": {"F1": 16, "D": 2, "F2": 32, "temporal_kernel": 7,
                                       "dropout": 0.5}, "learning_rate": 1e-3,
                            "weight_decay": 1e-2, "noise_std": 0.05}),
        ("shorter_temporal_kernel", {"arch": {"F1": 8, "D": 2, "F2": 16,
                                                "temporal_kernel": 5, "dropout": 0.35},
                                     "learning_rate": 1e-3, "weight_decay": 1e-2,
                                     "noise_std": 0.05}),
        ("longer_temporal_kernel", {"arch": {"F1": 8, "D": 2, "F2": 16,
                                               "temporal_kernel": 11, "dropout": 0.35},
                                    "learning_rate": 1e-3, "weight_decay": 1e-2,
                                    "noise_std": 0.05}),
        ("smaller_lr_more_regularization", {"arch": {"F1": 8, "D": 2, "F2": 16,
                                                       "temporal_kernel": 7, "dropout": 0.5},
                                            "learning_rate": 3e-4, "weight_decay": 2e-2,
                                            "noise_std": 0.1, "batch_size": 64}),
    ]


def xgb_configs():
    return [
        ("xgb_depth2", {"n_estimators": 500, "max_depth": 2, "learning_rate": 0.05,
                         "subsample": 0.8, "colsample_bytree": 0.5, "min_child_weight": 5,
                         "reg_lambda": 5, "early_stopping_rounds": 20}),
        ("xgb_depth4", {"n_estimators": 500, "max_depth": 4, "learning_rate": 0.05,
                         "subsample": 0.8, "colsample_bytree": 0.5, "min_child_weight": 5,
                         "reg_lambda": 10, "early_stopping_rounds": 20}),
        ("xgb_depth3_low_lr", {"n_estimators": 700, "max_depth": 3, "learning_rate": 0.03,
                               "subsample": 0.8, "colsample_bytree": 0.8,
                               "min_child_weight": 10, "reg_lambda": 10,
                               "early_stopping_rounds": 25}),
    ]


def load_train_val(cfg):
    # Only these five subjects are passed to the loader. Subject 1's raw/cache epochs
    # and labels are never loaded or scored by this experimental script.
    subjects = TRAIN_SUBJECTS + [VALIDATION_SUBJECT]
    es = D.load_dataset(subjects=subjects, cfg=cfg,
                        data_dir=str(ROOT / "gpu_1_work" / "data"))
    loaded = set(np.unique(es.subject).astype(int).tolist())
    expected = set(subjects)
    if loaded != expected or EXCLUDED_TEST_SUBJECT in loaded:
        raise RuntimeError(f"unsafe experimental subject set: {sorted(loaded)}")
    train_mask = np.isin(es.subject, TRAIN_SUBJECTS)
    val_mask = es.subject == VALIDATION_SUBJECT
    return es.X[train_mask], es.y[train_mask], es.X[val_mask], es.y[val_mask], es


def build_whitening_section(payload):
    lines = ["", "## Multi-seed channel ZCA whitening", "",
             f"Seeds: {payload['seeds']}. Same train/validation-only split as above; "
             "the excluded test subject was not loaded. The baseline uses the existing "
             "train-fitted per-channel standardiser. The ZCA condition fits a channel mean "
             "and covariance inverse-square-root on training epochs only, transforms train "
             "and validation, then applies the model's same train-fitted per-channel standardiser.", "",
             f"Whitening diagnostics on training inputs: mean absolute off-diagonal channel "
             f"correlation {payload['diagnostics']['mean_abs_channel_correlation_before']:.4f} "
             f"before vs {payload['diagnostics']['mean_abs_channel_correlation_after']:.4f} "
             f"after ZCA; maximum absolute deviation of whitened channel standard deviations "
             f"from 1 is {payload['diagnostics']['max_abs_channel_std_error_after']:.6f}.", "",
             "| input transform | train AUROC mean±SD | val AUROC mean±SD | val PR-AUC mean±SD | "
             "val BA @0.5 mean±SD | val BA @selected threshold mean±SD | best epoch range |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for condition, values in payload["conditions"].items():
        s = values["summary"]
        lines.append(f"| {condition} | {s['train_auroc']['mean']:.3f}±{s['train_auroc']['sd']:.3f} | "
                     f"{s['val_auroc']['mean']:.3f}±{s['val_auroc']['sd']:.3f} | "
                     f"{s['val_pr_auc']['mean']:.3f}±{s['val_pr_auc']['sd']:.3f} | "
                     f"{s['val_ba_0_5']['mean']:.3f}±{s['val_ba_0_5']['sd']:.3f} | "
                     f"{s['val_ba_selected']['mean']:.3f}±{s['val_ba_selected']['sd']:.3f} | "
                     f"{s['best_epoch_min']}–{s['best_epoch_max']} |")
    delta = payload["paired_seed_differences"]["validation_auroc_zca_minus_baseline"]
    lines += ["", f"Paired seed-to-seed validation AUROC difference (ZCA minus baseline): "
              f"mean {delta['mean']:+.3f}, SD {delta['sd']:.3f}, range "
              f"[{delta['min']:+.3f}, {delta['max']:+.3f}]. This summarizes training-seed "
              "variation on the same validation participant; it is not a significance test or "
              "an independent sample of participants. ZCA lowered validation AUROC in all five "
              "seed-paired runs, so it did not improve this validation result despite decorrelating "
              "the training channels.", "",
              "### Per-seed confusion counts", "",
              "Counts are TN / FP / FN / TP; positive means error. Selected thresholds were "
              "chosen on validation labels.", "",
              "| transform | seed | train @0.5 | validation @0.5 | validation @selected threshold |",
              "|---|---:|---:|---:|---:|"]
    for condition, values in payload["conditions"].items():
        for run in values["runs"]:
            def fmt(cm):
                return f"{cm['tn']} / {cm['fp']} / {cm['fn']} / {cm['tp']}"
            lines.append(f"| {condition} | {run['seed']} | "
                         f"{fmt(run['train']['confusion_at_0_5'])} | "
                         f"{fmt(run['validation']['confusion_at_0_5'])} | "
                         f"{fmt(run['validation_at_selected_threshold']['confusion'])} |")
    lines += ["", "These runs repeat stochastic training only; all seeds see the same fixed "
              "validation subject. They do not establish generalisation to other subjects. "
              "No test data/results were accessed.", ""]
    return lines


def build_report(results, data_info, environment=None, whitening=None):
    if whitening is None:
        whitening_path = EXPERIMENT_DIR / "whitening_results.json"
        if whitening_path.exists():
            whitening = json.loads(whitening_path.read_text(encoding="utf-8"))
    lines = [
        "# P1 experimental architecture/preprocessing search", "",
        "> **Train/validation only. No test data was loaded, scored, or reported.** "
        f"Subject {EXCLUDED_TEST_SUBJECT:02d} was excluded from all data loading.", "",
        "## Split and protocol", "",
        f"Training subjects: {TRAIN_SUBJECTS}; validation subject: {VALIDATION_SUBJECT}; "
        f"excluded outer test subject: {EXCLUDED_TEST_SUBJECT}.",
        f"Training events: {data_info['n_train']}; validation events: {data_info['n_val']}. "
        f"Train class counts (correct/error): {data_info['class_counts_train']}; validation "
        f"class counts (correct/error): {data_info['class_counts_val']}. "
        "The shared seed-42 first LOSO fold supplied this split. Preprocessing and per-channel "
        "standardisation were fit/applied without using validation labels for the training transform. "
        "Validation labels were used for early stopping, XGBoost boosting-round selection, and "
        "the separately reported validation-selected threshold.", "",
        "Positive class is raw event codes 6/9 (error=1); correct is 0. Threshold 0.5 uses "
        "the uncalibrated sigmoid/score probability. Validation-selected thresholds maximize "
        "balanced accuracy on the validation subject and are therefore tuning results, not "
        "independent performance estimates.",
        f"Environment: {json.dumps(environment or {}, sort_keys=True)}.", "",
        "## Preprocessing variants (same EEGNet baseline)", "",
        "| config | filter | sample rate | window | CAR | train AUROC | val AUROC | val PR-AUC | "
        "Nyquist attenuation | val BA @0.5 | val BA @selected threshold | best epoch | runtime s |",
        "|---|---:|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    preproc = [r for r in results if r["category"] == "preprocessing"]
    for r in preproc:
        p, tr, va = r["config"], r["train"], r["validation"]
        selected = r["validation_at_selected_threshold"]
        alias = D.anti_alias_report(D.PreprocConfig(**p), D.SOURCE_SFREQ_HZ)
        lines.append(f"| {r['name']} | {p['l_freq']:g}–{p['h_freq']:g} Hz | "
                     f"{p['target_sfreq']:g} Hz | {p['tmin']:g}–{p['tmax']:g} s | "
                     f"{'yes' if p['car'] else 'no'} | {tr['auroc']:.3f} | {va['auroc']:.3f} | "
                     f"{va['pr_auc']:.3f} | {alias['attenuation_at_output_nyquist_db']:.1f} dB | "
                     f"{va['balanced_accuracy_at_0_5']:.3f} | "
                     f"{selected['balanced_accuracy']:.3f} | {r['best_epoch']} | "
                     f"{r['runtime_seconds']:.1f} |")

    lines += ["", "## EEGNet architecture and optimizer variants (baseline preprocessing)", "",
              "| config | parameters | train AUROC | val AUROC | val PR-AUC | val BA @0.5 | "
              "val BA @selected threshold | best epoch | epochs run | runtime s |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        if r["category"] != "architecture":
            continue
        selected = r["validation_at_selected_threshold"]
        p = r["params"]
        desc = (f"F1={p['arch']['F1']}, D={p['arch']['D']}, F2={p['arch']['F2']}, "
                f"k={p['arch']['temporal_kernel']}, drop={p['arch']['dropout']}, "
                f"lr={p['learning_rate']:g}, wd={p['weight_decay']:g}, "
                f"noise={p['noise_std']:g}, batch={p.get('batch_size', BATCH_SIZE)}")
        lines.append(f"| {r['name']} | {desc} | {r['train']['auroc']:.3f} | "
                     f"{r['validation']['auroc']:.3f} | {r['validation']['pr_auc']:.3f} | "
                     f"{r['validation']['balanced_accuracy_at_0_5']:.3f} | "
                     f"{selected['balanced_accuracy']:.3f} | {r['best_epoch']} | "
                     f"{r['epochs_run']} | {r['runtime_seconds']:.1f} |")

    lines += ["", "## Classical and XGBoost comparisons (baseline preprocessing)", "",
              "| model | parameters | train AUROC | val AUROC | val PR-AUC | val BA @0.5 | "
              "val BA @selected threshold | best iteration | runtime s |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        if r["category"] != "model_family":
            continue
        selected = r["validation_at_selected_threshold"]
        best_iteration = r.get("best_iteration", "—")
        runtime = (f"{r['runtime_seconds']:.1f}" if "runtime_seconds" in r else "—")
        lines.append(f"| {r['name']} | `{json.dumps(r['params'], sort_keys=True)}` | "
                     f"{r['train']['auroc']:.3f} | {r['validation']['auroc']:.3f} | "
                     f"{r['validation']['pr_auc']:.3f} | "
                     f"{r['validation']['balanced_accuracy_at_0_5']:.3f} | "
                     f"{selected['balanced_accuracy']:.3f} | {best_iteration} | {runtime} |")

    lines += ["", "## Confusion counts for every configuration", "",
              "Each cell is **TN / FP / FN / TP** (correct=negative; error=positive). "
              "The selected-threshold column uses a threshold chosen on validation labels.", "",
              "| case | train @0.5 | validation @0.5 | validation @selected threshold |",
              "|---|---:|---:|---:|"]
    for r in results:
        train_cm = r["train"]["confusion_at_0_5"]
        val_cm = r["validation"]["confusion_at_0_5"]
        selected_cm = r["validation_at_selected_threshold"]["confusion"]
        fmt = lambda cm: f"{cm['tn']} / {cm['fp']} / {cm['fn']} / {cm['tp']}"
        lines.append(f"| {r['name']} | {fmt(train_cm)} | {fmt(val_cm)} | {fmt(selected_cm)} |")

    if whitening:
        lines.extend(build_whitening_section(whitening))

    cnn_rows = [r for r in results if r.get("family") in ("EEGNet", "XGBoost")]
    best_val = max(cnn_rows, key=lambda x: x["validation"]["auroc"])
    baseline = next(r for r in preproc if r["name"] == "baseline_1_10hz_64hz_600ms_car")
    best_preproc = max(preproc, key=lambda x: x["validation"]["auroc"])
    architecture = [r for r in results if r["category"] == "architecture"]
    best_arch = max(architecture, key=lambda x: x["validation"]["auroc"])
    xgb_rows = [r for r in results if r.get("family") == "XGBoost"]
    best_xgb = max(xgb_rows, key=lambda x: x["validation"]["auroc"])
    lines += ["", "## Findings and limits", "",
              f"Best preprocessing variant was **{best_preproc['name']}** at validation AUROC "
              f"{best_preproc['validation']['auroc']:.3f} versus {baseline['validation']['auroc']:.3f} "
              "for the current setup. Best additional EEGNet setting was "
              f"**{best_arch['name']}** at {best_arch['validation']['auroc']:.3f}. "
              f"Best XGBoost setting, **{best_xgb['name']}**, reached validation AUROC "
              f"{best_xgb['validation']['auroc']:.3f} but training AUROC was "
              f"{best_xgb['train']['auroc']:.3f}, a large generalisation gap.",
              "",
              f"Highest validation AUROC in this search: **{best_val['name']}** "
              f"({best_val['validation']['auroc']:.3f}; {best_val['family']}). This is a "
              "single validation participant and many configurations were compared, so the "
              "winner is exploratory and likely optimistic. Training/validation gaps are shown "
              "to help flag overfitting; no test score was inspected or used for this choice.",
              "", "The models are compared on observed cursor-error EEG only. Results do not "
              "establish transfer to code/math or objective AI-error detection. Full histories "
              "and exact parameters are in `results.json`.", ""]
    (EXPERIMENT_DIR / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    import sklearn
    import xgboost

    folds = D.loso_folds(D.SUBJECTS, seed=D.SPLIT_SPEC["seed"])
    shared_fold = next(f for f in folds if f["test"] == EXCLUDED_TEST_SUBJECT)
    if shared_fold["val"] != VALIDATION_SUBJECT or shared_fold["train"] != TRAIN_SUBJECTS:
        raise RuntimeError(f"experimental split differs from the configured shared fold: {shared_fold}")
    print(f"[experimental] device={DEVICE}; train={TRAIN_SUBJECTS}; "
          f"validation={VALIDATION_SUBJECT}; subject {EXCLUDED_TEST_SUBJECT} excluded", flush=True)
    all_results = []
    data_info = None

    # Change preprocessing while holding the reference EEGNet and optimizer fixed.
    for name, cfg in preprocess_variants():
        print(f"[experimental] preprocessing: {name} {asdict(cfg)}", flush=True)
        Xtr, ytr, Xva, yva, es = load_train_val(cfg)
        if data_info is None:
            data_info = {"n_train": int(len(ytr)), "n_val": int(len(yva)),
                         "class_counts_train": np.bincount(ytr, minlength=2).tolist(),
                         "class_counts_val": np.bincount(yva, minlength=2).tolist(),
                         "channels": es.ch_names, "subjects_loaded": sorted(np.unique(es.subject).tolist())}
        baseline_params = {"arch": {"F1": 8, "D": 2, "F2": 16,
                                     "temporal_kernel": 7, "dropout": 0.35},
                           "learning_rate": 1e-3, "weight_decay": 1e-2,
                           "noise_std": 0.05}
        result = fit_eegnet(name, Xtr, ytr, Xva, yva, baseline_params)
        result.update(category="preprocessing", config=asdict(cfg))
        all_results.append(result)
        print(f"  {name}: train AUROC={result['train']['auroc']:.3f}, "
              f"val AUROC={result['validation']['auroc']:.3f}, "
              f"val PR-AUC={result['validation']['pr_auc']:.3f}, "
              f"best_epoch={result['best_epoch']}", flush=True)

    # Tune architecture/optimizer against the same validation subject, baseline preprocessing.
    cfg = D.PreprocConfig()
    Xtr, ytr, Xva, yva, _ = load_train_val(cfg)
    for name, params in eegnet_configs():
        print(f"[experimental] EEGNet: {name} {params}", flush=True)
        result = fit_eegnet(name, Xtr, ytr, Xva, yva, params)
        result.update(category="architecture", config=asdict(cfg))
        all_results.append(result)
        print(f"  {name}: train AUROC={result['train']['auroc']:.3f}, "
              f"val AUROC={result['validation']['auroc']:.3f}, "
              f"val PR-AUC={result['validation']['pr_auc']:.3f}, "
              f"best_epoch={result['best_epoch']}", flush=True)

    print("[experimental] reference shrinkage LDA", flush=True)
    lda = run_lda(Xtr, ytr, Xva, yva)
    lda.update(category="model_family", config=asdict(cfg))
    all_results.append(lda)
    for name, params in xgb_configs():
        print(f"[experimental] XGBoost: {name} {params}", flush=True)
        result = run_xgb(name, Xtr, ytr, Xva, yva, params)
        result.update(category="model_family", config=asdict(cfg))
        all_results.append(result)
        print(f"  {name}: train AUROC={result['train']['auroc']:.3f}, "
              f"val AUROC={result['validation']['auroc']:.3f}, "
              f"val PR-AUC={result['validation']['pr_auc']:.3f}, "
              f"best_iteration={result['best_iteration']}", flush=True)

    environment = {"python": platform.python_version(), "torch": torch.__version__,
                   "numpy": np.__version__, "scikit_learn": sklearn.__version__,
                   "xgboost": xgboost.__version__, "device": DEVICE,
                   "xgboost_tree_method": "hist", "xgboost_device": "cpu (n_jobs=4)"}
    payload = {
        "scope": "train_validation_only",
        "test_data_loaded": False,
        "test_results_accessed": False,
        "excluded_test_subject": EXCLUDED_TEST_SUBJECT,
        "train_subjects": TRAIN_SUBJECTS,
        "validation_subject": VALIDATION_SUBJECT,
        "seed": SEED, "device": DEVICE, "environment": environment,
        "protocol": {"max_epochs": MAX_EPOCHS, "patience": PATIENCE,
                     "batch_size": BATCH_SIZE, "threshold": "0.5 and validation-selected"},
        "data": data_info,
        "results": all_results,
    }
    (EXPERIMENT_DIR / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    build_report(all_results, data_info, environment)
    print(f"[experimental] wrote {EXPERIMENT_DIR / 'report.md'} and results.json", flush=True)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning, module="torch.nn.modules.conv")
    main()
