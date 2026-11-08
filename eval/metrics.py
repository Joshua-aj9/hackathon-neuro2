"""Binary perceived-problem metrics (README section 8.1). Label 1 = error / perceived problem."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, roc_auc_score)


def expected_calibration_error(y, p, n_bins=10):
    y, p = np.asarray(y), np.asarray(p)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def binary_metrics(y_true, prob, threshold=0.5) -> dict:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(prob, dtype=float)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    both = len(np.unique(y)) == 2
    return {
        "n": int(len(y)),
        "prevalence_error": float(y.mean()),
        "threshold": float(threshold),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "auroc": float(roc_auc_score(y, p)) if both else float("nan"),
        "pr_auc": float(average_precision_score(y, p)) if both else float("nan"),
        "sensitivity": float(tp / (tp + fn)) if tp + fn else float("nan"),
        "specificity": float(tn / (tn + fp)) if tn + fp else float("nan"),
        "false_alarm_rate": float(fp / (tn + fp)) if tn + fp else float("nan"),
        "brier": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(y, p),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def per_subject(y_true, prob, subjects, threshold=0.5) -> dict:
    y, p, s = np.asarray(y_true), np.asarray(prob), np.asarray(subjects)
    return {str(sub): binary_metrics(y[s == sub], p[s == sub], threshold) for sub in np.unique(s)}


def subject_bootstrap_ci(y_true, prob, subjects, metric="balanced_accuracy", threshold=0.5,
                         n_boot=1000, seed=42) -> tuple[float, float]:
    """95% CI by resampling whole SUBJECTS (not epochs), so it reflects between-person variation."""
    y, p, s = np.asarray(y_true), np.asarray(prob), np.asarray(subjects)
    subs = np.unique(s)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(subs, size=len(subs), replace=True)
        idx = np.concatenate([np.where(s == x)[0] for x in pick])
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(binary_metrics(y[idx], p[idx], threshold)[metric])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired_subject_bootstrap_diff(y_true, prob_a, prob_b, subjects, metric="auroc", threshold=0.5,
                                  n_boot=2000, seed=42) -> dict:
    """metric(B) - metric(A) on identical events, with a 95% CI from resampling whole SUBJECTS
    (both models get the same resample, so shared subject difficulty cancels)."""
    y, a, b, s = (np.asarray(v) for v in (y_true, prob_a, prob_b, subjects))
    subs = np.unique(s)
    rng = np.random.default_rng(seed)

    def m(p, idx):
        return binary_metrics(y[idx], p[idx], threshold)[metric]

    everything = np.arange(len(y))
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([np.where(s == x)[0] for x in rng.choice(subs, size=len(subs), replace=True)])
        if len(np.unique(y[idx])) == 2:
            diffs.append(m(b, idx) - m(a, idx))
    per_sub = {str(x): m(b, np.where(s == x)[0]) - m(a, np.where(s == x)[0]) for x in subs}
    return {"metric": metric, "diff": float(m(b, everything) - m(a, everything)),
            "ci95": (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))),
            "subjects_better": int(sum(v > 0 for v in per_sub.values())), "n_subjects": len(subs),
            "per_subject": per_sub}


def high_score_reliability(y_true, prob, cut=0.8) -> dict:
    """Of events scored >= cut (what a review policy at that threshold would flag), how many are errors?"""
    y, p = np.asarray(y_true), np.asarray(prob)
    sel = p >= cut
    return {"cut": cut, "n_flagged": int(sel.sum()), "share_of_events": float(sel.mean()),
            "mean_predicted": float(p[sel].mean()) if sel.any() else float("nan"),
            "observed_error_share": float(y[sel].mean()) if sel.any() else float("nan")}


def label_permutation_pvalue(y_true, prob, metric="auroc", n_perm=1000, seed=42) -> float:
    """Shuffled-label sanity test: how often does a random labelling score as well?"""
    y, p = np.asarray(y_true), np.asarray(prob)
    rng = np.random.default_rng(seed)
    score = (lambda yy: roc_auc_score(yy, p)) if metric == "auroc" else (lambda yy: binary_metrics(yy, p)[metric])
    obs = score(y)
    null = [score(rng.permutation(y)) for _ in range(n_perm)]
    return float((np.sum(np.asarray(null) >= obs) + 1) / (n_perm + 1))


def interruptions(prob, threshold, n_steps=None) -> dict:
    """How often the policy would interrupt (review) at a threshold."""
    p = np.asarray(prob)
    k = int((p >= threshold).sum())
    return {"threshold": float(threshold), "reviews": k,
            "review_rate_per_step": float(k / (n_steps or len(p)))}
