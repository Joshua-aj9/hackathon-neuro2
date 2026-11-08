import numpy as np

from eval.metrics import binary_metrics, interruptions, subject_bootstrap_ci


def test_perfect_and_chance():
    y = np.array([0, 0, 1, 1])
    assert binary_metrics(y, [0.1, 0.2, 0.8, 0.9])["balanced_accuracy"] == 1.0
    assert binary_metrics(y, [0.4] * 4)["balanced_accuracy"] == 0.5   # always "no error" = chance


def test_confusion_counts():
    m = binary_metrics([0, 1, 1, 0], [0.9, 0.9, 0.1, 0.1])
    assert m["confusion"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}


def test_bootstrap_ci_is_ordered():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    p = np.clip(y * 0.6 + rng.normal(0.2, 0.2, 200), 0, 1)
    s = np.repeat(["a", "b", "c", "d"], 50)
    lo, hi = subject_bootstrap_ci(y, p, s, n_boot=200)
    assert 0 <= lo <= hi <= 1


def test_interruptions():
    assert interruptions([0.9, 0.1, 0.85, 0.2], 0.8)["reviews"] == 2
