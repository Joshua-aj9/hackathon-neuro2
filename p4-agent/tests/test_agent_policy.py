"""P4-owned contract tests for README sections 6.2, 6.5 and 7.4."""
import json

import numpy as np
import pytest

from eeg import EEGAdapter, PREDICTION_FIELDS, validate_prediction
from policy import decide
from workflow import Workflow

DECISION_FIELDS = {
    "step_id", "prompt_id", "step_text", "predictor_source", "trigger_probability",
    "policy_threshold", "policy_action", "revision_text", "human_accepted_revision",
    "decision_time_ms", "revision_time_ms",
}


@pytest.mark.parametrize("prob,confidence,quality,expected", [
    (0.91, 0.9, True, "review"), (0.1, 0.9, True, "continue"),
    (0.91, 0.9, False, "abstain"), (0.91, 0.59, True, "abstain"),
    (0.80, 0.60, True, "review"), (0.79, 0.60, True, "continue"),
])
def test_readme_policy(prob, confidence, quality, expected):
    assert decide(prob, confidence, quality) == expected


def test_configurable_policy():
    assert decide(0.91, 0.9, True, threshold=0.95) == "continue"
    assert decide(0.91, 0.9, True, min_confidence=0.95) == "abstain"


@pytest.mark.parametrize("value", [-0.1, 1.1, float("nan"), float("inf"), True, "0.9"])
def test_policy_rejects_invalid_scores(value):
    with pytest.raises(ValueError):
        decide(value, 0.9, True)


def test_mock_contract_and_batch_shape():
    adapter = EEGAdapter()
    metadata = {"events": [{"step_id": f"run:{i}", "step_number": i} for i in (1, 2, 3)]}
    predictions = adapter.predict_event(np.zeros((3, 64, 307), dtype=np.float32), metadata)
    assert len(predictions) == 3
    assert [p["prob_perceived_problem"] for p in predictions] == [0.10, 0.91, 0.35]
    for prediction in predictions:
        assert PREDICTION_FIELDS <= prediction.keys()
        validate_prediction(prediction)
        assert prediction["source"] == "mock" and prediction["is_live"] is False
    assert predictions == adapter.predict_event(None, metadata)
    with pytest.raises(ValueError):
        adapter.predict_event(np.zeros((3, 64), dtype=np.float32), metadata)
    with pytest.raises(ValueError):
        adapter.predict_event(np.zeros((2, 64, 307), dtype=np.float32), metadata)


@pytest.mark.parametrize("accept", [True, False])
def test_each_step_logs_once_with_complete_schema_and_revision(tmp_path, accept):
    w = Workflow(log_dir=tmp_path)
    adapter = EEGAdapter()
    for step_number in (1, 2, 3):
        w.present()
        prediction = adapter.predict_event(None, {"step_id": w.current["step_id"], "step_number": step_number})[0]
        w.receive(prediction, "mock")
        if step_number == 2:
            w.feedback("Yes")
            w.feedback("Submit", "Please revise this step.")
            w.perform_review()
            w.decide(accept)
        assert w.advance()
        w.finalize_decision()  # must not duplicate a finalized step
    rows = [json.loads(line) for line in (tmp_path / "decisions.jsonl").read_text().splitlines()]
    assert len(rows) == 3
    assert len({r["step_id"] for r in rows}) == 3
    assert [r["policy_action"] for r in rows] == ["continue", "review", "continue"]
    for row in rows:
        assert DECISION_FIELDS <= row.keys()
        assert row["decision_time_ms"] >= 0
        assert 0 <= row["trigger_probability"] <= 1
    assert rows[1]["human_accepted_revision"] is accept
    assert rows[1]["revision_text"]
    assert rows[1]["revision_time_ms"] >= rows[1]["decision_time_ms"]
    assert rows[0]["revision_time_ms"] is None
    assert rows[2]["revision_time_ms"] is None


@pytest.mark.parametrize("change", [{"quality_ok": False}, {"confidence": 0.59}])
def test_abstention_allows_next_step_and_is_logged(tmp_path, change):
    w = Workflow(log_dir=tmp_path)
    w.present()
    prediction = EEGAdapter().predict_event(None, {"step_id": w.current["step_id"], "step_number": 2})[0]
    prediction.update(change)
    assert w.receive(prediction, "mock")
    assert w.state == "running" and w.allowed
    assert "Signal unclear" in w.input_status
    assert w.advance()
    row = json.loads((tmp_path / "decisions.jsonl").read_text())
    assert row["policy_action"] == "abstain"
    assert row["revision_text"] is None


def test_replay_file_maps_rows_and_retains_original_source(tmp_path):
    records = EEGAdapter().predict_event(None, {"events": [
        {"step_id": f"old:{i}", "step_number": i} for i in (1, 2, 3)]})
    for row in records:
        row["source"] = "eeg_cnn"
    path = tmp_path / "preds_cnn.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in records))
    adapter = EEGAdapter("offline_replay", replay_path=path)
    for i in (1, 2, 3):
        prediction = adapter.predict_event(None, {"step_id": f"new:{i}", "step_number": i})[0]
        assert prediction["step_id"] == f"new:{i}"
        assert prediction["event_id"] == f"old:{i}"
        assert prediction["source"] == "offline_replay"
        assert prediction["original_source"] == "eeg_cnn"
        assert prediction["is_live"] is False
    with pytest.raises(ValueError):
        adapter.predict_event(None, {"step_id": "new:4", "step_number": 4})


def test_default_cap_counts_rejected_revision():
    w = Workflow(mode="Manual feedback", cooldown=0)
    w.present()
    w.pause()
    w.feedback("Yes")
    w.feedback("Submit", "Please revise this step.")
    w.perform_review()
    w.decide(False)
    w.advance()
    w.present()
    w.pause()
    w.feedback("Yes")
    w.feedback("Submit", "Please revise this step.")
    assert w.reviews == 1 and w.state == "awaiting_answer_continue"
    assert w.review_block()
    w.continue_after_answer()
    assert w.index == 2


def test_repeat_manual_request_does_not_erase_logged_revision(tmp_path):
    w = Workflow(mode="Manual feedback", cooldown=0, log_dir=tmp_path)
    w.present()
    w.pause()
    w.feedback("Yes")
    w.feedback("Submit", "Please revise this step.")
    w.perform_review()
    proposed = w.proposal
    w.decide(True)
    w.pause()
    w.feedback("Yes")
    w.feedback("Submit", "Please revise this step.")  # blocked by cap, without erasing the first revision
    w.continue_after_answer()
    row = json.loads((tmp_path / "decisions.jsonl").read_text())
    assert row["revision_text"] == proposed
    assert row["human_accepted_revision"] is True
