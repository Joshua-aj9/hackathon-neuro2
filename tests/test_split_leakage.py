import numpy as np

from eval.splits import check_no_leakage, loso_splits


def test_loso_never_leaks():
    subjects = np.repeat(["s1", "s2", "s3"], 10)
    trials = np.tile(np.arange(10), 3)
    folds = list(loso_splits(subjects))
    assert len(folds) == 3
    for _, tr, te in folds:
        assert check_no_leakage(tr, te, subjects, trials) == []


def test_leak_detected():
    subjects = np.array(["s1", "s1", "s2"])
    assert check_no_leakage(np.array([0]), np.array([1, 2]), subjects)
