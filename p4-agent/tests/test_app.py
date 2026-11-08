from pathlib import Path
import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
APP = Path(__file__).resolve().parents[1] / "app.py"


def button(app, label):
    return next(b for b in app.button if b.label == label)


def run(app):
    app.run()
    assert not app.exception
    return app


@pytest.mark.parametrize("decision", ["Accept revision", "Keep original"])
def test_yes_rerun_decision_completion_and_restart(decision):
    a = run(AppTest.from_file(str(APP)))
    button(a, "Continue").click()
    run(a)
    assert a.session_state.workflow.state == "paused_for_feedback"
    original = a.session_state.workflow.current["text"]
    button(a, "Yes").click()
    run(a)
    assert a.session_state.workflow.state == "awaiting_clarification"
    next(t for t in a.text_input if t.label == "Message").input("Please revise this step.")
    button(a, "Send").click()
    run(a)
    assert a.session_state.workflow.state == "awaiting_revision_decision"
    n = len(a.session_state.workflow.events)
    run(a)
    assert len(a.session_state.workflow.events) == n
    proposal = a.session_state.workflow.proposal
    button(a, decision).click()
    run(a)
    w = a.session_state.workflow
    assert w.current["text"] == (proposal if decision == "Accept revision" else original)
    for _ in range(2):
        button(a, "Continue").click()
        run(a)
    assert a.session_state.workflow.state == "completed"
    assert len(a.session_state.workflow.completed) == 3
    assert all(any(step["text"] == item.value for item in a.markdown) for step in a.session_state.workflow.completed)
    old = a.session_state.workflow.run_id
    button(a, "Restart").click()
    run(a)
    assert a.session_state.workflow.run_id != old
    assert not a.session_state.workflow.completed


def test_text_requires_submit_and_no_preserves_original():
    a = run(AppTest.from_file(str(APP)))
    button(a, "Continue").click()
    run(a)
    original = a.session_state.workflow.current["text"]
    next(t for t in a.text_input if t.label == "Message").input("How does this work?")
    run(a)
    assert a.session_state.workflow.state == "paused_for_feedback"
    assert a.session_state.workflow.reviews == 0
    next(t for t in a.text_input if t.label == "Message").input("How does this work?")
    button(a, "Send").click()
    run(a)
    assert a.session_state.workflow.current["text"] == original
    assert a.session_state.workflow.state == "awaiting_answer_continue"
    assert a.session_state.workflow.conversation[-2]["text"] == "How does this work?"


@pytest.mark.parametrize("mode", ["No feedback", "Manual feedback"])
def test_modes_and_integration_task(mode):
    a = run(AppTest.from_file(str(APP)))
    a.selectbox[0].select("Explain integration")
    a.selectbox[1].select(mode)
    button(a, "Restart").click()
    run(a)
    assert a.session_state.workflow.task == "Explain integration"
    if mode == "Manual feedback":
        button(a, "Request review").click()
        run(a)
        button(a, "No").click()
        run(a)
    else:
        button(a, "Continue").click()
        run(a)
    assert a.session_state.workflow.index == 1
    assert a.session_state.workflow.state == "running"


def test_live_unavailable_manual_fallback():
    a = run(AppTest.from_file(str(APP)))
    a.selectbox[2].select("live")
    button(a, "Restart").click()
    run(a)
    assert button(a, "Continue").disabled
    button(a, "Continue without EEG (manual fallback)").click()
    run(a)
    assert not button(a, "Continue").disabled


def test_auto_checkpoint_and_pause_cannot_be_bypassed():
    a = run(AppTest.from_file(str(APP)))
    a.checkbox[0].check()
    run(a)
    assert a.session_state.workflow.index == 0
    a.session_state.workflow.ready_at = -1
    run(a)
    assert a.session_state.workflow.index == 1
    assert a.session_state.workflow.state == "paused_for_feedback"
    n = len(a.session_state.workflow.events)
    for _ in range(3):
        run(a)
    assert a.session_state.workflow.index == 1
    assert len(a.session_state.workflow.events) == n
    original = a.session_state.workflow.current["text"]
    button(a, "No").click()
    run(a)
    assert a.session_state.workflow.state == "running"
    assert a.session_state.workflow.index == 2
    assert a.session_state.workflow.completed[1]["text"] == original


def test_probability_display_and_replay_abstention(tmp_path):
    import json
    from eeg import EEGAdapter
    record = EEGAdapter().predict_event(None, {"step_id": "saved:1", "step_number": 1})[0]
    record.update(source="eeg_cnn", quality_ok=False)
    path = tmp_path / "preds_cnn.jsonl"
    path.write_text(json.dumps(record))
    a = run(AppTest.from_file(str(APP)))
    a.selectbox[2].select("offline_replay")
    next(t for t in a.text_input if t.label.startswith("Replay JSONL")).input(str(path))
    button(a, "Restart").click()
    run(a)
    w = a.session_state.workflow
    w.presented_mono -= 1
    run(a)
    assert w.decision["policy_action"] == "abstain" and w.allowed
    captions = "\n".join(c.value for c in a.caption)
    assert "REPLAY - not a live reaction" in captions
    assert "Probability of perceived problem: 0.10" in captions
    assert "Confidence:" not in captions and "eeg_cnn" in captions
    assert "Signal unclear" in captions


def test_sidebar_threshold_changes_policy():
    a = run(AppTest.from_file(str(APP)))
    a.slider[0].set_value(0.95)
    button(a, "Restart").click()
    run(a)
    button(a, "Continue").click()
    run(a)
    assert a.session_state.workflow.index == 1
    assert a.session_state.workflow.decision["policy_action"] == "continue"
    assert a.session_state.workflow.threshold == 0.95


def visible_conversation_text(block):
    """Inspect the main tree excluding diagnostics, not just every rendered text."""
    parts = []
    for node in block.children.values():
        if node.type == "expander" and node.label == "Developer details":
            continue
        if hasattr(node, "children"):
            parts.append(visible_conversation_text(node))
        elif node.type in ("caption", "markdown", "text", "info", "success", "warning"):
            parts.append(str(node.value))
    return "\n".join(parts)


def test_yes_waits_across_reruns_and_no_new_steps_or_review():
    a = run(AppTest.from_file(str(APP)))
    assert a.session_state.workflow.interval == 8
    button(a, "Continue").click()
    run(a)
    assert "Anything Wrong?" in visible_conversation_text(a.main)
    button(a, "Yes").click()
    run(a)
    assert "What do you need help with?" in visible_conversation_text(a.main)
    count = len(a.session_state.workflow.events)
    for _ in range(3):
        run(a)
    w = a.session_state.workflow
    assert w.state == "awaiting_clarification" and w.index == 1 and w.reviews == 0
    assert len(w.events) == count
    assert not any(b.label in ("Accept revision", "Keep original", "Continue") for b in a.button)


def test_diagnostics_only_in_collapsed_details_and_advanced_controls():
    a = run(AppTest.from_file(str(APP)))
    text = visible_conversation_text(a.main)
    assert "Demo mode" in text
    for hidden in ("Probability", "Confidence", "MOCK", "REPLAY", "Source:", "Threshold:",
                   "not real LLM", a.session_state.workflow.run_id, "no review requested"):
        assert hidden not in text
    details = next(e for e in a.expander if e.label == "Developer details")
    assert not details.proto.expanded
    details_text = "\n".join(c.value for c in details.caption)
    assert "Probability" in details_text and "REPLAY" in details_text
    assert a.session_state.workflow.run_id in details_text
    assert len(details.get("download_button")) == 2
    advanced = next(e for e in a.sidebar.expander if e.label == "Advanced settings")
    assert not advanced.proto.expanded
    assert {s.label for s in advanced.selectbox} == {"Mode", "EEG source"}
    assert [slider.label for slider in advanced.slider] == ["Review probability threshold"]
    assert "confidence" not in details_text.lower()


def test_answer_waits_for_continue_even_with_auto_enabled():
    a = run(AppTest.from_file(str(APP)))
    button(a, "Continue").click()
    run(a)
    next(t for t in a.text_input if t.label == "Message").input("Explain that more simply.")
    button(a, "Send").click()
    run(a)
    w = a.session_state.workflow
    assert w.state == "awaiting_answer_continue"
    w.ready_at = -1
    count = len(w.events)
    run(a)
    assert a.session_state.workflow.index == 1
    assert len(a.session_state.workflow.events) == count
    button(a, "Continue").click()
    run(a)
    assert a.session_state.workflow.index == 2


def test_demo_replay_banner_and_visible_possible_issue():
    a = run(AppTest.from_file(str(APP)))
    a.selectbox[2].select("offline_replay")
    assert next(t for t in a.text_input if t.label.startswith("Replay JSONL")).value == "reports/demo_replay.jsonl"
    button(a, "Restart").click()
    run(a)
    text = visible_conversation_text(a.main)
    assert "REPLAY: EEG from a cursor-error task, not a live reaction" in text
    assert "Selected illustrative examples" in text
    a.session_state.workflow.presented_mono -= 1
    run(a)
    button(a, "Continue").click()
    run(a)
    a.session_state.workflow.presented_mono -= 1
    run(a)
    assert a.session_state.workflow.state == "paused_for_feedback"
    assert "Possible issue flagged" in visible_conversation_text(a.main)
    assert "Anything Wrong?" in visible_conversation_text(a.main)
