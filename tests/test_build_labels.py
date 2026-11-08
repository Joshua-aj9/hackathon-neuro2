import numpy as np

from eval.build_labels import mat_paths, verify_against_raw

# synthetic raw codes per (subject, session, run): 1 = trial start (not an outcome)
TYP = {(1, "s1", 0): np.array([1, 5, 6, 10, 9]), (2, "s2", 3): np.array([1, 10, 6])}


def test_correct_mapping_passes():
    rows = [("bnci013-s01-s1-r00-e0001", 0), ("bnci013-s01-s1-r00-e0002", 1),
            ("bnci013-s01-s1-r00-e0003", 0), ("bnci013-s01-s1-r00-e0004", 1), ("bnci013-s02-s2-r03-e0002", 1)]
    v = verify_against_raw(rows, TYP)
    assert v["ok"] == 5 and v["n_problems"] == 0


def test_flipped_labels_detected():
    # what MOABB "Target = error" would produce: every label inverted
    rows = [("bnci013-s01-s1-r00-e0001", 1), ("bnci013-s01-s1-r00-e0002", 0)]
    v = verify_against_raw(rows, TYP)
    assert len(v["flipped"]) == 2 and v["ok"] == 0


def test_wrong_index_or_id_format_detected():
    rows = [("bnci013-s01-s1-r00-e0000", 0),       # index 0 is TYP 1 -> off-by-one / wrong event
            ("bnci013-s01-s1-r00-e0099", 0),       # past the end of the run
            ("bnci013-s01-s1-r07-e0001", 0),       # run that doesn't exist
            ("s01_run0_ev1", 0)]                   # someone else's ID format
    v = verify_against_raw(rows, TYP)
    assert len(v["not_an_outcome_code"]) == 1
    assert len(v["missing_run_or_index"]) == 2
    assert v["bad_id"] == ["s01_run0_ev1"] and v["ok"] == 0


def test_missing_files_reported_without_download(tmp_path):
    (tmp_path / "raw" / "bnci2015_013").mkdir(parents=True)
    (tmp_path / "raw" / "bnci2015_013" / "Subject01_s1.mat").write_bytes(b"")
    found, missing = mat_paths(tmp_path)
    assert list(found) == [(1, "s1")] and len(missing) == 11
