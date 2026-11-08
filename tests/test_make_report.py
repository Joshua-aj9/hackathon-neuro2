import pytest

from eval.make_report import EventIdMismatch, evaluate, load_labels, load_preds


def _labels(n=20):
    return {f"bnci013-s{1 + i % 2:02d}-s1-r00-e{i:04d}": (f"s{1 + i % 2:02d}", int(i % 4 == 0)) for i in range(n)}


def _preds(ids):
    return {i: {"event_id": i, "prob_perceived_problem": 0.5, "is_live": False} for i in ids}


def test_fixture_report_runs(fixture_dir):
    labels = load_labels(fixture_dir / "fixture_labels.csv")
    preds, problems = load_preds(fixture_dir / "fixture_preds.jsonl")
    assert problems == []
    m = evaluate(labels, preds)
    assert m["n"] == len(labels) and m["n_missing_predictions"] == 0


def test_quality_ok_only_scores_subset_and_reports_coverage():
    labels = _labels()
    preds = _preds(sorted(labels))
    for i, k in enumerate(sorted(preds)):
        preds[k]["quality_ok"] = i % 5 != 0                       # 4 of 20 abstain
        preds[k]["prob_perceived_problem"] = 0.9 if labels[k][1] else 0.1
    m_all = evaluate(labels, preds)
    m_ok = evaluate(labels, preds, quality_ok_only=True)
    assert (m_all["n"], m_all["coverage"]) == (20, 1.0)
    assert (m_ok["n"], m_ok["coverage"]) == (16, 0.8)              # guard passed on all 20; 16 scored
    assert m_ok["subset"] == "quality_ok only" and set(m_ok["per_subject"]) == {"s01", "s02"}


def test_no_shared_ids_stops_with_examples():
    labels = _labels()
    preds = _preds([f"s01_run0_ev{i}" for i in range(20)])        # someone used their own ID format
    with pytest.raises(EventIdMismatch) as e:
        evaluate(labels, preds)
    msg = str(e.value)
    assert "only 0 of 20" in msg
    assert "bnci013-s01-s1-r00-e0000" in msg and "s01_run0_ev0" in msg


def test_low_coverage_stops_but_90_percent_passes():
    labels = _labels()
    ids = sorted(labels)
    with pytest.raises(EventIdMismatch, match="17 of 20"):        # 85% < 90%
        evaluate(labels, _preds(ids[:17]))
    m = evaluate(labels, _preds(ids[:18]))                          # exactly 90% is accepted
    assert m["n"] == 18 and m["n_missing_predictions"] == 2
