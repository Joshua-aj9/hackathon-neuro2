"""Compare current input standardisation with train-fitted channel ZCA whitening.

Train/validation only. It uses subjects 2,3,5,6 for training and subject 4 for
validation; subject 1 is not loaded. No test-set predictions or metrics are produced.
"""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_experiments as R  # noqa: E402
import data_alt as D  # noqa: E402

SEEDS = [11, 23, 42, 73, 101]
BASELINE_PARAMS = {
    "arch": {"F1": 8, "D": 2, "F2": 16, "temporal_kernel": 7, "dropout": 0.35},
    "learning_rate": 1e-3, "weight_decay": 1e-2, "noise_std": 0.05,
}


class ChannelZCA:
    """Symmetric inverse-square-root whitening over channels, fit on train epochs only."""

    def fit(self, X, relative_eigenvalue_floor=1e-6):
        n, channels, _ = X.shape
        samples = np.asarray(X, dtype=np.float64).transpose(0, 2, 1).reshape(-1, channels)
        self.mean_ = samples.mean(axis=0)
        centered = samples - self.mean_
        covariance = centered.T @ centered / max(len(centered) - 1, 1)
        eigval, eigvec = np.linalg.eigh(covariance)
        floor = max(float(eigval.max()) * relative_eigenvalue_floor, 1e-12)
        inv_sqrt = 1.0 / np.sqrt(np.maximum(eigval, floor))
        self.matrix_ = (eigvec * inv_sqrt) @ eigvec.T
        self.floor_ = floor
        return self

    def transform(self, X):
        centered = np.asarray(X, dtype=np.float64) - self.mean_[None, :, None]
        return np.einsum("cd,ndt->nct", self.matrix_, centered,
                         optimize=True).astype(np.float32)


def channel_diagnostics(X):
    samples = np.asarray(X, dtype=np.float64).transpose(0, 2, 1).reshape(-1, X.shape[1])
    corr = np.corrcoef(samples, rowvar=False)
    offdiag = ~np.eye(corr.shape[0], dtype=bool)
    std = samples.std(axis=0)
    return {"mean_abs_channel_correlation": float(np.mean(np.abs(corr[offdiag]))),
            "max_abs_channel_std_error_from_one": float(np.max(np.abs(std - 1.0)))}


def summarize(runs):
    keys = {
        "train_auroc": lambda r: r["train"]["auroc"],
        "val_auroc": lambda r: r["validation"]["auroc"],
        "val_pr_auc": lambda r: r["validation"]["pr_auc"],
        "val_ba_0_5": lambda r: r["validation"]["balanced_accuracy_at_0_5"],
        "val_ba_selected": lambda r: r["validation_at_selected_threshold"]["balanced_accuracy"],
    }
    summary = {}
    for key, get in keys.items():
        values = np.asarray([get(run) for run in runs], dtype=float)
        summary[key] = {"mean": float(values.mean()), "sd": float(values.std(ddof=0)),
                        "min": float(values.min()), "max": float(values.max())}
    best_epochs = [int(r["best_epoch"]) for r in runs]
    summary["best_epoch_min"] = min(best_epochs)
    summary["best_epoch_max"] = max(best_epochs)
    return summary


def main():
    all_subjects = D.loso_folds(D.SUBJECTS, seed=D.SPLIT_SPEC["seed"])
    fold = next(f for f in all_subjects if f["test"] == 1)
    if fold["train"] != [2, 3, 5, 6] or fold["val"] != 4:
        raise RuntimeError(f"expected train/val-only fold changed: {fold}")

    cfg = D.PreprocConfig()
    Xtr, ytr, Xva, yva, es = R.load_train_val(cfg)
    loaded = sorted(np.unique(es.subject).astype(int).tolist())
    if loaded != [2, 3, 4, 5, 6] or 1 in loaded:
        raise RuntimeError(f"refusing unexpected subject set: {loaded}")
    print(f"[whitening] device={R.DEVICE}; train={R.TRAIN_SUBJECTS}; "
          f"validation={R.VALIDATION_SUBJECT}; subject 1 excluded", flush=True)

    zca = ChannelZCA().fit(Xtr)
    Xtr_zca, Xva_zca = zca.transform(Xtr), zca.transform(Xva)
    diag_before, diag_after = channel_diagnostics(Xtr), channel_diagnostics(Xtr_zca)
    conditions = {"baseline_standardisation": [], "channel_zca_then_standardisation": []}
    inputs = {
        "baseline_standardisation": (Xtr, Xva),
        "channel_zca_then_standardisation": (Xtr_zca, Xva_zca),
    }
    for seed in SEEDS:
        for name, (xa, xb) in inputs.items():
            print(f"[whitening] condition={name} seed={seed}", flush=True)
            result = R.fit_eegnet(name, xa, ytr, xb, yva, BASELINE_PARAMS, seed=seed)
            result["input_transform"] = name
            conditions[name].append(result)
            print(f"  train AUROC={result['train']['auroc']:.3f} "
                  f"val AUROC={result['validation']['auroc']:.3f} "
                  f"val PR-AUC={result['validation']['pr_auc']:.3f} "
                  f"best epoch={result['best_epoch']} ({result['runtime_seconds']:.1f}s)",
                  flush=True)

    condition_data = {}
    for name, runs in conditions.items():
        condition_data[name] = {"summary": summarize(runs), "runs": runs}
    deltas = np.asarray([
        whitened["validation"]["auroc"] - baseline["validation"]["auroc"]
        for baseline, whitened in zip(conditions["baseline_standardisation"],
                                      conditions["channel_zca_then_standardisation"])
    ])
    payload = {
        "scope": "train_validation_only",
        "test_data_loaded": False,
        "test_results_accessed": False,
        "excluded_test_subject": 1,
        "train_subjects": R.TRAIN_SUBJECTS,
        "validation_subject": R.VALIDATION_SUBJECT,
        "subjects_loaded": loaded,
        "seeds": SEEDS,
        "device": R.DEVICE,
        "protocol": {"preprocessing": D.PREPROC_VERSION,
                     "whitening": "symmetric channel ZCA, inverse square root of training channel covariance",
                     "relative_eigenvalue_floor": 1e-6,
                     "post_transform": "same per-channel standardiser fitted on training data",
                     "max_epochs": R.MAX_EPOCHS, "patience": R.PATIENCE,
                     "thresholds": "0.5 and validation-selected"},
        "data": {"n_train": int(len(ytr)), "n_validation": int(len(yva)),
                 "train_class_counts_correct_error": np.bincount(ytr, minlength=2).tolist(),
                 "validation_class_counts_correct_error": np.bincount(yva, minlength=2).tolist(),
                 "n_channels": int(Xtr.shape[1]), "n_times": int(Xtr.shape[2])},
        "diagnostics": {
            "mean_abs_channel_correlation_before": diag_before["mean_abs_channel_correlation"],
            "mean_abs_channel_correlation_after": diag_after["mean_abs_channel_correlation"],
            "max_abs_channel_std_error_after": diag_after["max_abs_channel_std_error_from_one"],
            "mean_abs_channel_correlation_after_per_channel_standardiser":
                diag_after["mean_abs_channel_correlation"],
        },
        "paired_seed_differences": {
            "validation_auroc_zca_minus_baseline": {
                "mean": float(deltas.mean()), "sd": float(deltas.std(ddof=0)),
                "min": float(deltas.min()), "max": float(deltas.max()),
                "per_seed": {str(seed): float(delta) for seed, delta in zip(SEEDS, deltas)},
            }
        },
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "device": R.DEVICE, "gpu": torch.cuda.get_device_name(0)
                        if R.DEVICE == "cuda" else None},
        "conditions": condition_data,
        "runtime_seconds": round(sum(run["runtime_seconds"] for rows in conditions.values()
                                      for run in rows), 2),
    }
    result_path = HERE / "whitening_results.json"
    result_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    base_path = HERE / "results.json"
    base = json.loads(base_path.read_text(encoding="utf-8"))
    R.build_report(base["results"], base["data"], base.get("environment"), whitening=payload)
    print(f"[whitening] wrote {result_path} and refreshed {HERE / 'report.md'} "
          f"in {payload['runtime_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
