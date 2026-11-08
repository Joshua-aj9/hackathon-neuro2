"""CPU baselines evaluated with leave-one-subject-out (README section 8.1).

    python -m eval.baselines --data data/processed/epochs.npz

Expected npz keys: X (B, C, T) float32, y (B,) 0/1 with 1 = error, subject (B,), trial (B,) optional.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from eval.metrics import binary_metrics
from eval.splits import check_no_leakage, loso_splits


def erp_features(X, n_bins=12):
    """Mean amplitude in n_bins equal time windows per channel -> (B, C * n_bins)."""
    B, C, T = X.shape
    edges = np.linspace(0, T, n_bins + 1).astype(int)
    return np.stack([X[:, :, a:b].mean(axis=2) for a, b in zip(edges[:-1], edges[1:])], axis=2).reshape(B, -1)


MODELS = {
    "class_prior": None,
    "shrinkage_lda": lambda: make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
    "logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
}


def run(X, y, subjects, trials=None):
    F = erp_features(X)
    y = np.asarray(y).astype(int)
    probs = {name: np.zeros(len(y)) for name in MODELS}
    for sub, tr, te in loso_splits(subjects):
        errs = check_no_leakage(tr, te, subjects, trials)
        if errs:
            raise RuntimeError(f"leakage in fold {sub}: {errs}")
        for name, make in MODELS.items():
            if make is None:
                probs[name][te] = y[tr].mean()          # predicts training prevalence for everyone
            else:
                m = make().fit(F[tr], y[tr])            # scaler fitted on training subjects only
                probs[name][te] = m.predict_proba(F[te])[:, 1]
    return probs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="reports/baseline_metrics.json")
    a = ap.parse_args()
    d = np.load(a.data, allow_pickle=False)
    probs = run(d["X"], d["y"], d["subject"], d["trial"] if "trial" in d.files else None)
    res = {name: binary_metrics(d["y"], p) for name, p in probs.items()}
    with open(a.out, "w") as f:
        json.dump(res, f, indent=2)
    for name, r in res.items():
        print(f"{name:14s} bal_acc {r['balanced_accuracy']:.3f}  auroc {r['auroc']:.3f}")
    print("saved", a.out)
