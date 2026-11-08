import json

import pytest

from agent import TASKS, review
from eeg import EEGAdapter
from workflow import Workflow


class Clock:
    value = 100.0
    def __call__(self):
        return self.value


def event(w, prob=0.91, **extra):
    record = EEGAdapter().predict_event(None, {"step_id": w.current["step_id"], "step_number": 1})[0]
    return dict(record, prob_perceived_problem=prob, **extra)


def paused(**kwargs):
    w = Workflow(**kwargs)
    w.present()
    w.receive(event(w), "mock")
    return w


def test_high_score_stops_next_step_and_no_resumes_unchanged():
    w = paused()
    original = w.current["text"]
    assert w.state == "paused_for_feedback"
    assert not w.advance()
    assert w.index == 0 and not w.completed
    w.feedback("No")
    assert w.state == "running" and w.index == 1
    assert w.completed[0]["text"] == original


def test_low_score_and_reading_interval():
    clock = Clock()
    w = Workflow(clock=clock, interval=5)
    w.present()
    assert w.receive(event(w, 0.10), "mock")
    assert not w.advance(automatic=True)
    clock.value += 5
    assert w.advance(automatic=True)


@pytest.mark.parametrize("accept", [True, False])
def test_persistent_yes_and_revision_decision(accept):
    w = paused()
    original = w.current["text"]
    w.feedback("Yes")
    w.feedback("Submit", "Please revise this step.")
    assert w.state == "responding"
    w.present()  # A rerun must not reset review.
    assert not w.advance()
    w.perform_review()
    proposed = w.proposal
    assert w.state == "awaiting_revision_decision"
    n = len(w.events)
    w.perform_review()
    assert len(w.events) == n
    w.decide(accept)
    assert w.current["text"] == (proposed if accept else original)
    assert w.reviews == 1 and w.advance()


def test_actual_text_and_current_step_reach_reviewer():
    w = paused()
    original = w.current["text"]
    w.feedback("Submit", "Why does this work?")
    received = []
    def spy(*args):
        received.append(args)
        return {"response": "Explanation only", "revision": None}
    w.perform_review(spy)
    assert received == [(w.task, 0, original, "Why does this work?")]
    assert w.current["text"] == original and w.state == "awaiting_answer_continue"
    assert w.conversation[-1]["text"] == "Explanation only"


@pytest.mark.parametrize("task", TASKS)
def test_scripted_questions_do_not_imply_revision(task):
    assert review(task, 0, "current", "Why?")["revision"] is None
    assert len(TASKS[task]) == 3


def test_empty_submission_is_not_an_action():
    w = paused()
    n = len(w.events)
    w.feedback("Submit", "  ")
    assert len(w.events) == n and w.state == "paused_for_feedback"


def test_duplicate_and_stale():
    w = paused()
    old = dict(w.eeg_event)
    w.feedback("No")
    n = len(w.events)
    assert not w.receive(old, "mock")
    assert len(w.events) == n
    w.present()
    assert not w.receive(old, "mock")
    assert not w.receive(dict(old, event_id="new-id"), "mock")
    assert not w.allowed and w.state == "running"
    assert not w.advance()


@pytest.mark.parametrize("changes", [None, {"prob_perceived_problem": "maybe"},
    {"quality_ok": None}, {"is_live": True}, {"is_live": "false"},
    {"confidence": float("nan")}, {"prob_perceived_problem": 1.01},
    {"confidence": -0.1}, {"source": ""}, {"model_version": ""}])
def test_invalid_missing_require_explicit_fallback(changes):
    w = Workflow()
    w.present()
    payload = None if changes is None else dict(event(w, 0.10), **changes)
    assert not w.receive(payload, "mock")
    assert not w.allowed and not w.advance()
    w.manual_fallback()
    assert w.allowed
    assert not any(e["action"] == "prediction_received" for e in w.events)


def test_cooldown_and_limit_never_bypass_pause():
    clock = Clock()
    w = paused(clock=clock, cooldown=10, max_reviews=1)
    w.feedback("Submit", "Please revise this step.")
    w.perform_review()
    w.decide(False)
    w.advance()
    w.present()
    w.pause()
    w.feedback("Yes")
    assert w.state == "awaiting_clarification" and not w.advance()
    w.feedback("Submit", "Please revise this step.")
    assert w.reviews == 1 and w.state == "awaiting_answer_continue"
    assert not w.advance(automatic=True)
    w.continue_after_answer()
    assert w.index == 2


def test_cooldown_blocks_submitted_request_until_later_checkpoint():
    clock = Clock()
    w = paused(clock=clock, cooldown=10, max_reviews=3)
    w.feedback("Submit", "Please revise this step.")
    w.perform_review()
    w.decide(False)
    w.advance()
    w.present()
    w.pause()
    w.feedback("Submit", "Please revise this step.")
    assert w.reviews == 1 and w.state == "awaiting_answer_continue"
    clock.value += 10
    assert not w.advance(automatic=True)
    w.continue_after_answer()
    w.present()
    w.pause()
    w.feedback("Submit", "Please revise this step.")
    assert w.state == "responding" and w.reviews == 2


def test_event_logs_once_and_restart(tmp_path):
    w = paused(log_dir=tmp_path)
    count = len(w.events)
    for _ in range(5):
        w.present()
        w.perform_review()
        w.receive(w.eeg_event, "mock")
    assert len(w.events) == count
    lines = [json.loads(line) for line in w.log_path.read_text().splitlines()]
    assert lines == w.events
    assert all("utc" in e and "monotonic" in e for e in lines)
    new = w.restart()
    assert new.run_id != w.run_id and new.index == 0
    assert new.state == "running" and not new.seen and not new.completed
    assert not new.conversation and new.reviews == 0 and new.proposal is None


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("mode", ["No feedback", "Manual feedback"])
def test_completed_answer_remains(task, mode):
    w = Workflow(task=task, mode=mode)
    for _ in range(3):
        w.present()
        assert w.advance()
    assert w.state == "completed" and w.current is None
    assert [s["text"] for s in w.completed] == TASKS[task]
    assert not w.advance()


def test_replay_preserves_provenance_and_requires_step_binding():
    w = Workflow()
    w.present()
    record = event(w, source="saved-model-output")
    adapter = EEGAdapter.from_jsonl(json.dumps(record))
    result = adapter.predict_event(None, {"step_id": w.current["step_id"], "step_number": 1})[0]
    assert w.receive(result, adapter.mode)
    assert w.eeg_event["original_source"] == "saved-model-output"
    assert w.eeg_event["source"] == "offline_replay"
    with pytest.raises(ValueError):
        adapter.predict_event(None, {"step_id": "another-step", "step_number": 1})
    with pytest.raises(NotImplementedError):
        EEGAdapter("live").predict_event(None, {})
    with pytest.raises(ValueError):
        EEGAdapter.from_jsonl("[1,2]")


def test_decision_and_review_timings_are_monotonic():
    clock = Clock()
    w = Workflow(clock=clock)
    w.present()
    clock.value += 0.25
    w.receive(event(w), "mock")
    decision = next(e for e in w.events if e["action"] == "policy_decision")
    assert decision["decision_time_ms"] == 250
    assert decision["trigger_probability"] == 0.91
    assert decision["policy_threshold"] == 0.80
    w.feedback("Yes")
    w.feedback("Submit", "Please revise this step.")
    def reviewer(*args):
        clock.value += 0.125
        return {"response": "Scripted check", "revision": "Clarified step"}
    w.perform_review(reviewer)
    response = next(e for e in w.events if e["action"] == "review_response")
    assert response["revision_time_ms"] == 375
    assert response["agent_call_time_ms"] == 125


def test_handled_prediction_not_reprocessed_after_resume():
    w = paused()
    handled = dict(w.eeg_event)
    w.feedback("No")
    for _ in range(3):
        assert not w.receive(handled, "mock")
    assert w.state == "running" and w.index == 1
    assert sum(e["action"] == "pause" for e in w.events) == 1
