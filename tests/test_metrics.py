import numpy as np

from eval.metrics import (binary_metrics, high_score_reliability, interruptions, paired_subject_bootstrap_diff,
                          subject_bootstrap_ci)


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


def test_paired_bootstrap_diff_sign_and_ci():
    rng = np.random.default_rng(1)
    s = np.repeat(["a", "b", "c", "d", "e", "f"], 100)
    y = rng.integers(0, 2, 600)
    weak = np.clip(0.5 + 0.1 * (y - 0.5) + rng.normal(0, 0.25, 600), 0, 1)
    strong = np.clip(0.5 + 0.6 * (y - 0.5) + rng.normal(0, 0.25, 600), 0, 1)
    d = paired_subject_bootstrap_diff(y, weak, strong, s, n_boot=300)
    assert d["diff"] > 0 and d["ci95"][0] > 0 and d["subjects_better"] == 6
    same = paired_subject_bootstrap_diff(y, weak, weak, s, n_boot=50)
    assert same["diff"] == 0 and same["ci95"] == (0.0, 0.0) and same["subjects_better"] == 0


def test_high_score_reliability():
    r = high_score_reliability([1, 0, 1, 0], [0.9, 0.85, 0.2, 0.1], cut=0.8)
    assert r["n_flagged"] == 2 and r["observed_error_share"] == 0.5


def test_interruptions():
    assert interruptions([0.9, 0.1, 0.85, 0.2], 0.8)["reviews"] == 2
