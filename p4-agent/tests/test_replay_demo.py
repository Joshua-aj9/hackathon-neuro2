import json
from pathlib import Path

from eeg import EEGAdapter
from workflow import Workflow
from test_workflow import Clock
from eval.schema import validate_decision
from eval.check_timeline import check_timeline

DEMO = Path(__file__).resolve().parents[2] / "reports/demo_replay.jsonl"
IDS = ["bnci013-s02-s1-r00-e0001", "bnci013-s01-s1-r01-e0046", "bnci013-s06-s1-r00-e0004"]


def test_selected_replay_decisions_and_timeline(tmp_path):
    clock = Clock()
    w = Workflow(log_dir=tmp_path, clock=clock)
    adapter = EEGAdapter("offline_replay", replay_path=DEMO)
    for i in range(1, 4):
        w.present()
        prediction = adapter.predict_event(None, {"step_id": w.current["step_id"], "step_number": i})[0]
        assert prediction["event_id"] == IDS[i - 1]
        assert w.receive(prediction, "offline_replay")
        assert w.decision is None and w.pending_prediction
        assert not w.advance()
        count = len(w.events)
        for _ in range(3):
            assert not w.process_pending_prediction()
        assert len(w.events) == count
        clock.value += 0.601
        assert w.process_pending_prediction()
        if i == 2:
            assert w.state == "paused_for_feedback"
            w.feedback("Yes")
            w.feedback("Submit", "Please revise this step.")
            w.perform_review()
            w.decide(False)
        assert w.advance()
    rows = [json.loads(line) for line in (tmp_path / "decisions.jsonl").read_text().splitlines()]
    assert [r["event_id"] for r in rows] == IDS
    assert [r["policy_action"] for r in rows] == ["continue", "review", "abstain"]
    for row in rows:
        assert not validate_decision(row)
        assert row["stimulus_onset_ms"] == 0
        assert row["epoch_start_ms_from_event"] == 0
        assert row["epoch_end_ms_from_event"] == 600
        assert row["decision_time_ms"] >= 600
    timeline = check_timeline(rows)
    assert timeline["n_with_problems"] == 0
    assert not timeline["skipped"]


def test_unavailable_with_allowed_flag_finalizes_as_abstain(tmp_path):
    w = Workflow(log_dir=tmp_path)
    w.present()
    w.allowed = True  # Regression for fallback/partial state without a prediction.
    w.finalize_decision()
    assert w.decisions[0]["predictor_source"] == "unavailable"
    assert w.decisions[0]["policy_action"] == "abstain"
    assert w.decisions[0]["trigger_probability"] is None
    assert not validate_decision(w.decisions[0])


def test_replay_restart_before_epoch_end_does_not_invent_a_decision():
    w = Workflow(clock=Clock())
    w.present()
    prediction = EEGAdapter("offline_replay", replay_path=DEMO).predict_event(
        None, {"step_id": w.current["step_id"], "step_number": 1})[0]
    w.receive(prediction, "offline_replay")
    fresh = w.restart()
    assert w.decisions[0]["policy_action"] == "abstain"
    assert w.decisions[0]["trigger_probability"] is None
    assert not validate_decision(w.decisions[0])
    assert fresh.pending_prediction is None
