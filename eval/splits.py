"""Subject-grouped splits and leakage checks (README sections 6.6 and 8.4)."""

from __future__ import annotations

import json

import numpy as np


def loso_splits(subjects):
    """Yield (held_out_subject, train_idx, test_idx) for leave-one-subject-out."""
    s = np.asarray(subjects)
    for sub in sorted(np.unique(s).tolist()):
        yield sub, np.where(s != sub)[0], np.where(s == sub)[0]


def check_no_leakage(train_idx, test_idx, subjects, trials=None) -> list[str]:
    """Return problems: same subject or same trial on both sides of a split."""
    s = np.asarray(subjects)
    errs = []
    overlap = set(s[train_idx]) & set(s[test_idx])
    if overlap:
        errs.append(f"subjects in both train and test: {sorted(map(str, overlap))}")
    if trials is not None:
        t = np.asarray(trials)
        tov = set(zip(s[train_idx], t[train_idx])) & set(zip(s[test_idx], t[test_idx]))
        if tov:
            errs.append(f"{len(tov)} (subject, trial) pairs in both train and test")
    if len(set(train_idx) & set(test_idx)):
        errs.append("same epoch index in train and test")
    return errs


def save_splits(subjects, path="configs/splits_loso.json"):
    out = [{"held_out": str(sub), "test_idx": te.tolist()} for sub, _, te in loso_splits(subjects)]
    with open(path, "w") as f:
        json.dump(out, f)
    return path
