import numpy as np

from eval.check_labels import check, class_counts


def test_runs_on_fixture_and_saves_plot(fixture_dir, tmp_path):
    fig = tmp_path / "figures" / "erp_by_class.png"
    res = check(fixture_dir / "fixture_epochs.npz", fig)
    o = res["overall"]
    assert o["n"] == 240 and o["n_error"] + o["n_correct"] == 240
    assert sorted(res["per_subject"]) == [f"s{i:02d}" for i in range(1, 7)]
    assert sum(c["n"] for c in res["per_subject"].values()) == 240
    assert 0.15 <= o["error_share"] <= 0.30           # fixture mimics BNCI2015-013 (~20-25% errors)
    assert not any("overall" in f for f in res["flags"])
    assert not any("channels not found" in f for f in res["flags"])
    assert res["figure"] == str(fig) and fig.stat().st_size > 10_000


def test_flags_backwards_mapping():
    # ~75% "error" is what a flipped mapping gives on BNCI2015-013 (e.g. MOABB "Target" taken as error)
    y = np.r_[np.ones(31), np.zeros(9)]
    res = class_counts(y, ["s01"] * 40)
    assert any("overall error share" in f for f in res["flags"])


def test_flags_per_subject_and_non_binary_labels():
    y = np.r_[np.ones(5), np.zeros(15), np.zeros(20)]          # s01 25%, s02 0%
    res = class_counts(y, ["s01"] * 20 + ["s02"] * 20)
    assert any("subject s02" in f for f in res["flags"])
    assert not any("subject s01" in f for f in res["flags"])
    assert any("0/1" in f for f in class_counts([0, 1, 2], ["a"] * 3)["flags"])


def test_missing_channels_reported(tmp_path):
    rng = np.random.default_rng(0)
    p = tmp_path / "e.npz"
    np.savez(p, X=rng.normal(size=(20, 2, 50)), y=np.r_[np.ones(4), np.zeros(16)].astype(int),
             subject=np.array(["s01"] * 20), ch_names=np.array(["Pz", "Cz"]), sfreq=100.0)
    res = check(p, tmp_path / "f.png")
    assert any("FCz" in f for f in res["flags"]) and res["figure"]
