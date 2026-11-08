#!/usr/bin/env python
"""P2 -- train + leave-one-subject-out evaluation of the alternative ErrP decoders.

    python eeg/train_alt.py                       # full run on real BNCI2015-013
    python eeg/train_alt.py --synthetic --quick   # software smoke test (never report)

Per LOSO fold: one held-out TEST subject; one training subject is set aside as VAL for
early stopping, Platt calibration and threshold choice. Standardisation is fitted on
the fold's training subjects only. Final model selection uses mean *validation* AUROC
(never test). Deliverables (README section 5, P2):
    models/eeg_alt.pt  models/alt_metadata.json  reports/alt_metrics.json
plus reports/alt_loso_predictions.csv (per-epoch held-out predictions for P4 replay /
P5 comparison) and reports/alt_label_audit.json.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import platform
import sys
import time
from dataclasses import asdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import (average_precision_score, brier_score_loss,  # noqa: E402
                             confusion_matrix, roc_auc_score)

import data_alt as D  # noqa: E402
import models_alt as M  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STOCHASTIC = {"tcn"}
BASELINES = {"lda_shuffled", "prior"}


# --------------------------------------------------------------------------- args

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", help="optional YAML; keys under 'alt:' (or top level) override defaults")
    p.add_argument("--data-dir", default=None, help="default: $NEURO_DATA_DIR or <repo>/data")
    p.add_argument("--subjects", default="1,2,3,4,5,6")
    p.add_argument("--models", default="lda,lda_shuffled,riemann,tcn,tcn_ens",
                   help="tcn_ens = mean of the per-seed TCN logits (no extra training in LOSO)")
    p.add_argument("--align", default="none", choices=["none", "ea"],
                   help="ea = per-subject Euclidean alignment from UNLABELLED epochs (uses the "
                        "test subject's unlabelled EEG -- transductive; declared in the report)")
    p.add_argument("--seeds", default="42,43,44", help="TCN seeds (stability check)")
    p.add_argument("--device", default="auto")
    p.add_argument("--max-epochs", type=int, default=150)
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--tcn-monitor", default="auroc", choices=["auroc", "loss"],
                   help="TCN early-stopping criterion on the val subject (v1 used 'loss')")
    p.add_argument("--tcn-lr", type=float, default=3e-4, help="TCN learning rate (v1: 1e-3)")
    p.add_argument("--final-model", default="auto", help="auto|lda|riemann|tcn|none")
    p.add_argument("--l-freq", type=float, default=1.0)
    p.add_argument("--h-freq", type=float, default=10.0)
    p.add_argument("--tmax", type=float, default=0.6)
    p.add_argument("--sfreq", type=float, default=64.0)
    p.add_argument("--zero-phase", action="store_true", help="offline-only filtfilt")
    p.add_argument("--channels", default=None,
                   help="comma-separated channel subset, e.g. 'unicorn' or Fz,C3,Cz,C4,Pz,PO7,Oz,PO8 "
                        "(CAR is then computed over these channels only)")
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--out-dir", default=None, help="root for models/ and reports/ (default: repo)")
    p.add_argument("--synthetic", action="store_true", help="SOFTWARE TEST DATA ONLY")
    p.add_argument("--quick", action="store_true", help="1 seed, 15 epochs (smoke test)")
    p.add_argument("--verbose", action="store_true")
    a = p.parse_args(argv)
    if a.config:
        import yaml
        with open(a.config) as f:
            cfg = yaml.safe_load(f) or {}
        for k, v in (cfg.get("alt", cfg) or {}).items():
            k = k.replace("-", "_")
            if hasattr(a, k):
                setattr(a, k, v)
    if a.quick:
        a.seeds, a.max_epochs, a.patience = str(a.seeds).split(",")[0], 15, 5
    if a.synthetic:
        a.out_dir = a.out_dir or os.path.join(REPO, "runs", "synthetic")
        if os.path.abspath(a.out_dir) == REPO:
            p.error("--synthetic must not write into the repo's models/ or reports/")
    a.out_dir = a.out_dir or REPO
    a.device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    return a


# --------------------------------------------------------------------------- metrics

def best_threshold(y, p):
    """Threshold maximising balanced accuracy on VALIDATION data (ties -> nearest 0.5)."""
    cands = np.unique(np.concatenate([np.quantile(p, np.linspace(0.01, 0.99, 99)), [0.5]]))
    scores = [(_bal_acc(y, p >= t), -abs(t - 0.5), t) for t in cands]
    return float(max(scores)[2])


def _bal_acc(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    return 0.5 * (sens + spec)


def bin_metrics(y, pred):
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, pred, labels=[0, 1]).ravel())
    sens = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    return {"balanced_accuracy": round(0.5 * (sens + spec), 4), "sensitivity": round(sens, 4),
            "specificity": round(spec, 4), "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp}}


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def _auc(y, s):
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


def summarise(R):
    """R: dict of arrays for one (model, seed) across all LOSO folds."""
    y, p, s, thr, subj = R["y"], R["prob"], R["score"], R["thr"], R["subject"]
    out = {
        "n": int(len(y)), "prevalence_error": round(float(y.mean()), 4),
        # pooled across folds -> use per-fold calibrated probs (raw scores differ in scale)
        "auroc": round(_auc(y, p), 4) if R["name"] != "prior" else 0.5,
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "brier": round(float(brier_score_loss(y, p)), 4), "ece_10bin": round(ece(y, p), 4),
        "at_threshold_0.5": bin_metrics(y, p >= 0.5),
        "at_val_threshold": bin_metrics(y, p >= thr),
        "per_subject": {},
    }
    for sj in np.unique(subj):
        m = subj == sj
        out["per_subject"][int(sj)] = {
            "n": int(m.sum()), "prevalence_error": round(float(y[m].mean()), 4),
            "auroc": round(_auc(y[m], s[m]), 4) if R["name"] != "prior" else 0.5,
            "val_threshold": round(float(thr[m][0]), 4),
            **bin_metrics(y[m], p[m] >= thr[m]),
        }
    aucs = [v["auroc"] for v in out["per_subject"].values()]
    bas = [v["balanced_accuracy"] for v in out["per_subject"].values()]
    out["per_subject_auroc_mean"] = round(float(np.nanmean(aucs)), 4)
    out["per_subject_auroc_std"] = round(float(np.nanstd(aucs)), 4)
    out["per_subject_bal_acc_mean"] = round(float(np.mean(bas)), 4)
    out["mean_val_auroc"] = round(float(np.nanmean(R["val_auroc"])), 4)
    return out


# --------------------------------------------------------------------------- core

UNICORN_CHANNELS = ["Fz", "C3", "Cz", "C4", "Pz", "PO7", "Oz", "PO8"]   # g.tec Unicorn Hybrid Black


def parse_channels(spec) -> list:
    if isinstance(spec, (list, tuple)):
        return list(spec)
    return list(UNICORN_CHANNELS) if str(spec).strip().lower() == "unicorn" else \
        [c.strip() for c in str(spec).split(",") if c.strip()]


def model_version(name, args) -> str:
    align = "_ea" if getattr(args, "align", "none") == "ea" else ""
    if getattr(args, "channels", None):
        align += f"_ch{len(parse_channels(args.channels))}"
    if name not in ("tcn", "tcn_ens"):
        return f"eeg_alt_{name}_v1{align}"
    if (args.tcn_monitor, args.tcn_lr) == ("auroc", 3e-4):
        v = M.TCN_VERSION
    elif (args.tcn_monitor, args.tcn_lr) == ("loss", 1e-3):
        v = "v1"
    else:
        v = f"custom_{args.tcn_monitor}_lr{args.tcn_lr:g}"
    base = "tcn" if name == "tcn" else f"tcn_ens{len(str(args.seeds).split(','))}"
    return f"eeg_alt_{base}_{v}{align}"


def _tcn_kw(args):
    return dict(max_epochs=args.max_epochs, patience=args.patience, verbose=args.verbose,
                monitor=args.tcn_monitor, lr=args.tcn_lr)


def calibrate(m, Xva, yva):
    sv = m.decision(Xva)
    cal = M.PlattCalibrator().fit(sv, yva)
    return cal, best_threshold(yva, cal.predict(sv)), sv


def fit_one(name, seed, Xtr, ytr, Xva, yva, args):
    kw = {}
    if name == "tcn":
        kw = _tcn_kw(args)
    elif name == "tcn_ens":
        kw = {**_tcn_kw(args), "seeds": [int(s) for s in str(args.seeds).split(",")]}
    t0 = time.time()
    m = M.build(name, seed=seed, device=args.device, **kw).fit(Xtr, ytr, Xva, yva)
    cal, thr, sv = calibrate(m, Xva, yva)
    return m, cal, thr, sv, time.time() - t0


def run_loso(es, model_names, seeds, args):
    folds = D.loso_folds(np.unique(es.subject))
    acc = {}          # (name, seed) -> lists
    fold_log = []
    want_ens = "tcn_ens" in model_names
    model_names = [n for n in model_names if n != "tcn_ens"]
    if want_ens and "tcn" not in model_names:
        model_names.append("tcn")          # the ensemble is built from the per-seed TCNs
    for f in folds:
        tr, va, te = np.isin(es.subject, f["train"]), es.subject == f["val"], es.subject == f["test"]
        std = M.Standardiser().fit(es.X[tr])
        Xtr, Xva, Xte = std.transform(es.X[tr]), std.transform(es.X[va]), std.transform(es.X[te])
        ytr, yva, yte = es.y[tr], es.y[va], es.y[te]
        qmax = float(np.quantile(np.abs(Xtr).max(axis=(1, 2)), 0.995))   # training-only rule
        quality = np.isfinite(Xte).all(axis=(1, 2)) & (np.abs(Xte).max(axis=(1, 2)) <= qmax)
        print(f"[fold test={f['test']} val={f['val']} train={f['train']}] "
              f"n_train={len(ytr)} n_val={len(yva)} n_test={len(yte)}", flush=True)
        jobs = [("prior", 0)] + [(n, s) for n in model_names
                                 for s in (seeds if n in STOCHASTIC else seeds[:1])]
        if want_ens:
            jobs.append(("tcn_ens", 0))
        members = []
        for name, seed in jobs:
            if name == "prior":
                score = np.full(len(yte), ytr.mean())
                prob, thr, val_auc, secs, lat = score, 0.5, 0.5, 0.0, 0.0
            else:
                if name == "tcn_ens":        # reuse this fold's per-seed TCNs: no extra training
                    t0 = time.time()
                    m = M.TCNEnsemble.from_members(members)
                    cal, thr, sv = calibrate(m, Xva, yva)
                    secs = time.time() - t0
                else:
                    m, cal, thr, sv, secs = fit_one(name, seed, Xtr, ytr, Xva, yva, args)
                    if name == "tcn":
                        members.append(m)
                t0 = time.perf_counter()
                score = m.decision(Xte)
                lat = (time.perf_counter() - t0) * 1000 / len(Xte)
                prob = cal.predict(score)
                val_auc = _auc(yva, sv)
            key = (name, seed)
            d = acc.setdefault(key, {k: [] for k in
                                     ("y", "prob", "score", "thr", "subject", "event_id", "val_auroc",
                                      "quality", "lat_ms")})
            d["quality"].append(quality); d["lat_ms"].append(np.full(len(yte), lat))
            d["y"].append(yte); d["prob"].append(prob); d["score"].append(score)
            d["thr"].append(np.full(len(yte), thr)); d["subject"].append(es.subject[te])
            d["event_id"].append(es.event_id[te]); d["val_auroc"].append(val_auc)
            fold_log.append({**f, "model": name, "seed": seed, "val_auroc": round(val_auc, 4),
                             "test_auroc": round(_auc(yte, score), 4) if name != "prior" else 0.5,
                             "val_threshold": round(thr, 4), "fit_seconds": round(secs, 1),
                             **({"best_epoch": m.best_epoch, "n_epochs_run": len(m.history),
                                 "val_auroc_curve": [h["val_auroc"] for h in m.history],
                                 "val_loss_curve": [h["val_loss"] for h in m.history]}
                                if name == "tcn" else {}),
                             **({"members_seeds": m.seeds,
                                 "members_best_epoch": [x.best_epoch for x in m.members]}
                                if name == "tcn_ens" else {})})
            print(f"   {name:13s} seed={seed:<3d} val_auc={val_auc:.3f} "
                  f"test_auc={fold_log[-1]['test_auroc']:.3f} ({secs:.1f}s)", flush=True)
    results = {}
    for (name, seed), d in acc.items():
        R = {k: (np.concatenate(v) if k != "val_auroc" else np.array(v)) for k, v in d.items()}
        R["name"] = name
        results[(name, seed)] = R
    return results, folds, fold_log


def export_final(es, name, args, out_models):
    """Train on all subjects except one calibration subject; save checkpoint + metadata."""
    seed = int(args.seeds.split(",")[0])
    subjects = sorted(np.unique(es.subject).tolist())
    calib = int(np.random.default_rng(D.SPLIT_SPEC["seed"]).permutation(subjects)[0])
    tr, va = es.subject != calib, es.subject == calib
    std = M.Standardiser().fit(es.X[tr])
    Xtr, Xva = std.transform(es.X[tr]), std.transform(es.X[va])
    m, cal, thr, _, _ = fit_one(name, seed, Xtr, es.y[tr], Xva, es.y[va], args)
    qmax = float(np.quantile(np.abs(Xtr).max(axis=(1, 2)), 0.995))

    cfg = es.cfg
    inp = {"ch_names": list(es.ch_names), "sfreq": es.sfreq, "n_times": cfg.n_times(),
           "units": D.UNITS, "tmin_s": cfg.tmin, "tmax_s": cfg.tmax,
           "preprocessing_version": D.PREPROC_VERSION, "preproc": asdict(cfg)}
    meta = {
        "format": "neural-critic/eeg_alt/v1", "source": "eeg_alt",
        "model_type": name, "model_version": model_version(name, args),
        "dataset": "synthetic (SOFTWARE TEST ONLY)" if es.notes.get("synthetic") else D.DATASET,
        "license": D.LICENSE, "synthetic": bool(es.notes.get("synthetic")),
        "label_map": {"0": "correct cursor movement", "1": "erroneous cursor movement"},
        "train_subjects": [s for s in subjects if s != calib], "calibration_subject": calib,
        "input": inp, "threshold_val_opt": thr,
        "quality": {"rule": "all finite and max |z| <= max_abs_z", "max_abs_z": qmax},
        "confidence_definition": "2*|p_calibrated - 0.5| (distance from the decision "
                                 "boundary in calibrated probability); 0 when quality_ok is False",
        "caveat": "Trained on observed-CURSOR ErrPs. Not validated on code/math reading (H2).",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": seed, "torch": torch.__version__,
        "alignment": "ea" if args.align == "ea" else None,
    }
    if args.align == "ea":
        meta["alignment_note"] = (
            "Euclidean alignment: inputs must be whitened per user. Pass "
            "metadata['alignment_whitener'] = predict_alt.alignment_whitener(<that user's "
            "unlabelled preprocessed epochs>) to predict_event; labels are not needed.")
    ckpt = {**meta, "standardiser": std.state(), "platt": cal.state()}
    if name == "tcn":
        ckpt["arch"] = m.net.kwargs
        ckpt["state_dict"] = {k: v.cpu() for k, v in m.net.state_dict().items()}
        meta["arch"] = m.net.kwargs
        meta["best_epoch"] = m.best_epoch
    elif name == "tcn_ens":
        ckpt["arch"] = m.members[0].net.kwargs
        ckpt["state_dicts"] = [{k: v.cpu() for k, v in x.net.state_dict().items()} for x in m.members]
        meta["arch"] = ckpt["arch"]
        meta["members_seeds"] = m.seeds
        meta["members_best_epoch"] = [x.best_epoch for x in m.members]
    else:
        ckpt["sklearn_pickle"] = pickle.dumps(m.clf)
    os.makedirs(out_models, exist_ok=True)
    pt = os.path.join(out_models, "eeg_alt.pt")
    torch.save(ckpt, pt)
    with open(os.path.join(out_models, "alt_metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return pt, meta


def main(argv=None):
    args = parse_args(argv)
    t_start = time.time()
    out_models, out_reports = os.path.join(args.out_dir, "models"), os.path.join(args.out_dir, "reports")
    os.makedirs(out_reports, exist_ok=True)
    cfg = D.PreprocConfig(l_freq=args.l_freq, h_freq=args.h_freq, tmax=args.tmax,
                          target_sfreq=args.sfreq, zero_phase=args.zero_phase,
                          channels=parse_channels(args.channels) if args.channels else None)
    # P1's anti-alias guard (data_alt): checked against the real 512 Hz source even for
    # --synthetic runs, so a config that would fail on real data fails here first.
    anti_alias = D.anti_alias_report(cfg, D.SOURCE_SFREQ_HZ)
    subjects = [int(s) for s in str(args.subjects).split(",")]
    seeds = [int(s) for s in str(args.seeds).split(",")]
    models = [m for m in str(args.models).split(",") if m]
    if "riemann" in models and not M.riemann_available():
        print("[train_alt] pyriemann not installed -> skipping 'riemann' (pip install pyriemann)")
        models.remove("riemann")
    print(f"[train_alt] device={args.device} models={models} seeds={seeds} "
          f"synthetic={args.synthetic} out={args.out_dir}", flush=True)

    if args.synthetic:
        es = D.synthetic_dataset(cfg=cfg, n_chans=len(cfg.channels) if cfg.channels else 64)
        if cfg.channels:
            es.ch_names = list(cfg.channels)
    else:
        es = D.load_dataset(subjects, cfg, args.data_dir, use_cache=not args.no_cache)
    if cfg.channels and list(es.ch_names) != list(cfg.channels):
        raise RuntimeError(f"channel order {es.ch_names} != requested {cfg.channels}")
    audit = D.label_audit(es)
    with open(os.path.join(out_reports, "alt_label_audit.json"), "w") as f:
        json.dump({**audit, "notes": es.notes}, f, indent=2, default=str)
    print(f"[train_alt] epochs={es.X.shape} error_rate={audit['error_rate_overall']} "
          f"diffwave={audit.get('difference_wave')}", flush=True)

    # Models see aligned epochs if --align ea; the P5 handover (epochs.npz/labels.csv) and
    # the label audit always use the shared UNALIGNED epochs, identical to P1's.
    es_model = es
    if args.align == "ea":
        es_model = es.subset(np.ones(len(es.y), bool))
        es_model.X = M.align_per_subject(es.X, es.subject)
        print("[train_alt] Euclidean alignment applied per subject (unlabelled epochs only)",
              flush=True)

    results, folds, fold_log = run_loso(es_model, models, seeds, args)

    # per-epoch held-out predictions
    with open(os.path.join(out_reports, "alt_loso_predictions.csv"), "w") as f:
        f.write("model,seed,test_subject,event_id,y_true,score,prob,val_threshold\n")
        for (name, seed), R in results.items():
            for i in range(len(R["y"])):
                f.write(f"{name},{seed},{R['subject'][i]},{R['event_id'][i]},{R['y'][i]},"
                        f"{R['score'][i]:.6f},{R['prob'][i]:.6f},{R['thr'][i]:.6f}\n")

    summary = {}
    for (name, seed), R in results.items():
        summary.setdefault(name, {"per_seed": {}})["per_seed"][seed] = summarise(R)
    for name, s in summary.items():
        ps = list(s["per_seed"].values())
        s["auroc_mean_over_seeds"] = round(float(np.mean([v["auroc"] for v in ps])), 4)
        s["auroc_std_over_seeds"] = round(float(np.std([v["auroc"] for v in ps])), 4)
        s["mean_val_auroc"] = round(float(np.mean([v["mean_val_auroc"] for v in ps])), 4)

    cands = {n: s["mean_val_auroc"] for n, s in summary.items() if n not in BASELINES}
    final_name = max(cands, key=cands.get) if args.final_model == "auto" else args.final_model
    print(f"[train_alt] selection by mean VAL auroc: {cands} -> {final_name}", flush=True)

    handover = write_p5_handover(es, results, final_name, seeds[0], args, out_reports)

    final, latency = None, None
    if final_name != "none":
        pt, meta = export_final(es_model, final_name, args, out_models)
        import predict_alt
        predict_alt.load_model(pt, force_reload=True)
        md = {k: meta["input"][k] for k in ("ch_names", "sfreq", "units", "preprocessing_version")}
        x1 = np.ascontiguousarray(es.X[:1])            # raw (unaligned) input, as a caller has
        if args.align == "ea":
            md["alignment_whitener"] = predict_alt.alignment_whitener(es.X[es.subject == es.subject[0]])
            # check the exported model sees exactly what training saw
            ref = M.apply_whitener(md["alignment_whitener"], x1)
            if not np.allclose(ref, es_model.X[:1], atol=1e-3):
                raise RuntimeError("alignment mismatch between training and predict_alt")
        latency = {"cpu_batch1": M.time_it(lambda: predict_alt.predict_event(x1, md))}
        final = {"checkpoint": os.path.relpath(pt, args.out_dir), "model_type": final_name,
                 "calibration_subject": meta["calibration_subject"],
                 "threshold_val_opt": meta["threshold_val_opt"]}

    report = {
        "role": "P2 -- alternative decoder", "synthetic": bool(args.synthetic),
        "WARNING": "SYNTHETIC SOFTWARE TEST -- DO NOT REPORT" if args.synthetic else None,
        "dataset": None if args.synthetic else D.DATASET, "license": D.LICENSE,
        "label_map": audit["label_map"],
        "preprocessing": {**asdict(cfg), "version": D.PREPROC_VERSION, "anti_alias": anti_alias},
        "split_spec": D.SPLIT_SPEC, "folds": folds, "selection_rule": "max mean validation AUROC",
        "model_versions": {n: model_version(n, args) for n in summary if n != "prior"},
        "tcn_training": {"monitor": args.tcn_monitor, "lr": args.tcn_lr,
                         "patience": args.patience, "max_epochs": args.max_epochs},
        "revision_note": "TCN v2 changed after the v1 run (reports/alt_v1/): early stopping on "
                         "val AUROC + lr 3e-4, motivated only by v1 VALIDATION curves "
                         "(val BCE minimum at epoch 0-2). LDA/Riemann unchanged. v3 candidates "
                         "(pre-registered before any v3 result): tcn_ens (3-seed logit mean) and "
                         "--align ea; chosen by validation AUROC only.",
        "alignment": {"method": args.align,
                      "note": None if args.align == "none" else
                      "Euclidean alignment per subject from UNLABELLED epochs, including the "
                      "test subject's (transductive: needs unlabelled calibration EEG from a "
                      "new user). Labels never used."},
        "models": summary, "fold_log": fold_log, "final_model": final,
        "inference_latency": latency, "p5_handover": handover,
        "env": {"python": platform.python_version(), "torch": torch.__version__,
                "device": args.device,
                "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None},
        "runtime_s": round(time.time() - t_start, 1),
        "caveats": ["Observed-cursor ErrP decoder; says nothing about code/math reading (H2).",
                    "6 subjects: per-subject scores are noisy; see per_subject and seed std.",
                    "Val-optimised threshold chosen on the calibration subject only."],
    }
    with open(os.path.join(out_reports, "alt_metrics.json"), "w") as f:
        json.dump(report, f, indent=2, default=str)
    write_markdown(report, os.path.join(out_reports, "alt_report.md"))
    print(f"[train_alt] done in {report['runtime_s']}s -> {out_reports}", flush=True)
    return report


def subject_id(s) -> str:
    return f"s{int(s):02d}"


def write_p5_handover(es, results, final_name, seed, args, out_reports):
    """Files README_P5.md asks P1/P2 for:
    reports/preds_alt.jsonl (+ preds_alt_<model>.jsonl): held-out LOSO predictions, README 6.2
    payload, one line per event; data/processed/labels.csv; data/processed/epochs.npz."""
    files = {}
    tmin_ms, tmax_ms = int(round(es.cfg.tmin * 1000)), int(round(es.cfg.tmax * 1000))
    for (name, s), R in results.items():
        if name == "prior" or (name in STOCHASTIC and s != seed):
            continue
        lines = []
        for i in range(len(R["y"])):
            q = bool(R["quality"][i])
            p = float(R["prob"][i])
            lines.append(json.dumps({
                "event_id": str(R["event_id"][i]), "source": "eeg_alt",
                "prob_perceived_problem": round(p, 6),
                "confidence": round(2 * abs(p - 0.5), 6) if q else 0.0,
                "quality_ok": q, "model_version": f"{model_version(name, args)}_loso",
                "epoch_start_ms_from_event": tmin_ms, "epoch_end_ms_from_event": tmax_ms,
                "inference_latency_ms": round(float(R["lat_ms"][i]), 4), "is_live": False}))
        targets = [f"preds_alt_{name}.jsonl"] + (["preds_alt.jsonl"] if name == final_name else [])
        for t in targets:
            with open(os.path.join(out_reports, t), "w") as f:
                f.write("\n".join(lines) + "\n")
            files[t] = name

    proc = os.path.join(os.path.join(args.out_dir, "data") if args.synthetic
                        else (args.data_dir or D.default_data_dir()), "processed")
    os.makedirs(proc, exist_ok=True)
    subj = np.array([subject_id(s) for s in es.subject])
    with open(os.path.join(proc, "labels.csv"), "w", newline="") as f:
        f.write("event_id,subject_id,label\n")
        f.writelines(f"{e},{s},{int(y)}\n" for e, s, y in zip(es.event_id, subj, es.y))
    np.savez_compressed(os.path.join(proc, "epochs.npz"), X=es.X, y=es.y, subject=subj,
                        trial=es.event_id, ch_names=np.array(es.ch_names), sfreq=es.sfreq,
                        units=D.UNITS, preprocessing_version=D.PREPROC_VERSION)
    return {"predictions": files, "labels": os.path.join(proc, "labels.csv"),
            "epochs": os.path.join(proc, "epochs.npz"),
            "note": "label 1 = error (raw TYP 6/9). data/processed is gitignored (CC BY-NC-ND)."}


def write_markdown(r, path):
    L = ["# P2 alternative decoder -- LOSO results", ""]
    if r["preprocessing"].get("channels"):
        ch = r["preprocessing"]["channels"]
        L += [f"> **Channel subset: {len(ch)} channels ({', '.join(ch)}), CAR over these only.** "
              "A separate model for the Unicorn live demo: these numbers do not replace the "
              "64-channel results.", ""]
    if r["alignment"]["method"] != "none":
        L += [f"> **Alignment: {r['alignment']['method']}** -- {r['alignment']['note']}", ""]
    if r["synthetic"]:
        L += ["> **SYNTHETIC SOFTWARE TEST -- DO NOT REPORT THESE NUMBERS**", ""]
    L += [f"Dataset: {r['dataset']} | preprocessing {r['preprocessing']['version']} "
          f"({r['preprocessing']['l_freq']}-{r['preprocessing']['h_freq']} Hz, "
          f"{'zero-phase' if r['preprocessing']['zero_phase'] else 'causal'}, "
          f"{r['preprocessing']['tmin']}-{r['preprocessing']['tmax']} s @ "
          f"{r['preprocessing']['target_sfreq']} Hz; "
          f"{r['preprocessing']['anti_alias']['attenuation_at_output_nyquist_db']} dB at output Nyquist)", "",
          "Balanced accuracy / sensitivity / specificity shown at the fixed 0.5 threshold (as in "
          "P1's report) and at each fold's validation-selected threshold.", "",
          "| model | AUROC (pooled) | per-subj AUROC | bal.acc @0.5 | sens/spec @0.5 "
          "| bal.acc @val thr | sens/spec @val thr | PR-AUC | Brier | ECE | val AUROC |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, s in r["models"].items():
        v = list(s["per_seed"].values())[0]
        seeds = len(s["per_seed"])
        auc = f"{s['auroc_mean_over_seeds']:.3f}" + (f" ± {s['auroc_std_over_seeds']:.3f} ({seeds} seeds)"
                                                    if seeds > 1 else "")
        b, h = v["at_val_threshold"], v["at_threshold_0.5"]
        L.append(f"| {name} | {auc} | {v['per_subject_auroc_mean']:.3f} ± {v['per_subject_auroc_std']:.3f} "
                 f"| {h['balanced_accuracy']:.3f} | {h['sensitivity']:.3f} / {h['specificity']:.3f} "
                 f"| {b['balanced_accuracy']:.3f} | {b['sensitivity']:.3f} / {b['specificity']:.3f} "
                 f"| {v['pr_auc']:.3f} (prev {v['prevalence_error']:.2f}) | {v['brier']:.3f} "
                 f"| {v['ece_10bin']:.3f} | {s['mean_val_auroc']:.3f} |")
    if r["final_model"]:
        L += ["", f"Exported: `{r['final_model']['checkpoint']}` ({r['final_model']['model_type']}), "
                  f"CPU latency batch=1: {r['inference_latency']['cpu_batch1']}"]
    L += ["", *[f"- {c}" for c in r["caveats"]]]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
