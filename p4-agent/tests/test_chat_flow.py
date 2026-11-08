import json

import pytest

from agent import TASKS
from test_workflow import Clock, event, paused
from workflow import Workflow


def test_default_interval_and_each_new_step_has_fresh_timer():
    clock = Clock()
    w = Workflow(mode="No feedback", clock=clock)
    assert w.interval == 8
    clock.value += 100  # Time before presentation must not eat the interval.
    w.present()
    assert w.ready_at == 208
    clock.value = 207.9
    assert not w.advance(automatic=True)
    clock.value = 208
    assert w.advance(automatic=True)
    clock.value = 300
    w.present()
    assert w.ready_at == 308
    assert not w.advance(automatic=True)
    w.present()
    assert w.ready_at == 308


def test_no_bypasses_timer_exactly_once_and_preserves_decision(tmp_path):
    clock = Clock()
    w = paused(clock=clock, interval=80, log_dir=tmp_path)
    original = w.current["text"]
    old_event = dict(w.eeg_event)
    w.feedback("No")
    assert w.index == 1 and w.completed[0]["text"] == original
    assert not w.presented and not w.reviews
    count = len(w.events)
    w.feedback("No")
    assert len(w.events) == count and w.index == 1
    w.present()
    assert w.ready_at == clock.value + 80
    assert not w.receive(old_event, "mock")
    row = json.loads((tmp_path / "decisions.jsonl").read_text())
    assert row["revision_text"] is None and row["policy_action"] == "review"


def test_yes_persists_without_invoking_review_or_advancing():
    clock = Clock()
    w = paused(clock=clock)
    w.feedback("Yes")
    assert w.state == "awaiting_clarification"
    assert w.conversation[-1]["text"] == "What do you need help with?"
    count = len(w.events)
    def forbidden(*args):
        pytest.fail("Yes must not call the handler")
    for _ in range(5):
        clock.value += 100
        w.present()
        w.feedback("Yes")
        w.perform_review(forbidden)
        assert not w.advance(automatic=True)
    assert len(w.events) == count
    assert w.index == 0 and w.reviews == 0 and w.proposal is None
    assert not any(e["action"] == "review_requested" for e in w.events)


@pytest.mark.parametrize("yes_first", [False, True])
def test_message_forwarded_unchanged_once_and_answer_waits(yes_first):
    w = paused()
    if yes_first:
        w.feedback("Yes")
    text = "  Explain that more simply.  "
    calls = []
    def handler(*args):
        calls.append(args)
        return {"response": "A simple answer", "revision": None}
    original = w.current["text"]
    w.feedback("Submit", text)
    w.feedback("Submit", text)
    w.perform_review(handler)
    w.perform_review(handler)
    w.feedback("Submit", text)
    assert calls == [(w.task, 0, original, text)]
    assert w.task_context == [text]
    assert w.state == "awaiting_answer_continue"
    assert not w.advance(automatic=True)
    assert w.current["text"] == original
    w.continue_after_answer()
    w.continue_after_answer()
    assert w.index == 1


@pytest.mark.parametrize("accept", [True, False])
def test_for_loop_steering_only_updates_remaining_steps_on_accept(accept):
    w = paused()
    original_steps = [s["text"] for s in w.steps]
    w.feedback("Submit", "Use a for loop instead.")
    w.perform_review()
    assert w.state == "awaiting_revision_decision"
    assert [s["text"] for s in w.steps] == original_steps
    assert not w.advance(automatic=True)
    w.decide(accept)
    assert w.task_context == ["Use a for loop instead."]
    assert bool(w.steering) is accept
    w.advance()
    w.present()
    assert ("for number in" in w.current["text"]) is accept
    assert w.current["original"] == original_steps[1]
    applied = [e for e in w.events if e["action"] == "steering_applied"]
    assert len(applied) == int(accept)


def test_intuition_steering_changes_remaining_output_and_is_logged():
    w = paused(task="Explain integration")
    original = w.current["text"]
    w.feedback("Submit", "Focus on the mathematical intuition.")
    w.perform_review()
    assert w.current["text"] == original and w.proposal is None
    assert w.state == "awaiting_answer_continue"
    assert w.steering[0]["comment"] == "Focus on the mathematical intuition."
    w.continue_after_answer()
    w.present()
    assert "Imagine cutting" in w.current["text"]
    assert w.current["text"] != TASKS[w.task][1]
    w.receive(event(w, 0.1), "mock")
    w.advance()
    w.present()
    assert "triangle" in w.current["text"]


def test_unsupported_request_is_honest_preserved_and_does_not_rewrite():
    w = paused()
    originals = [s["text"] for s in w.steps]
    text = "Prove a new theorem about galaxies"
    w.feedback("Submit", text)
    w.perform_review()
    assert "can’t handle that request" in w.conversation[-1]["text"]
    assert w.task_context == [text]
    assert [s["text"] for s in w.steps] == originals
    assert w.proposal is None and w.state == "awaiting_answer_continue"
    assert any(e["action"] == "unsupported_request" and e["comment"] == text for e in w.events)


def test_question_about_dividing_by_two_is_answered_without_revision():
    w = paused(task="Explain integration")
    w.feedback("Submit", "Why did you divide by two?")
    w.perform_review()
    assert "triangle" in w.conversation[-1]["text"]
    assert w.proposal is None and w.state == "awaiting_answer_continue"


def test_originals_revisions_and_context_survive_completion_and_reset():
    w = paused(mode="Manual feedback")
    # Manual-feedback mode already allows continuation; explicitly pause it.
    w.pause()
    original = w.current["text"]
    w.feedback("Submit", "Use a for loop instead.")
    w.perform_review()
    proposed = w.proposal
    w.decide(True)
    w.advance()
    for _ in range(2):
        w.present()
        w.advance()
    assert w.state == "completed"
    assert w.completed[0]["original"] == original
    assert w.completed[0]["text"] == proposed
    assert w.task_context and w.conversation and w.steering
    fresh = w.restart()
    assert not fresh.task_context and not fresh.conversation and not fresh.steering
