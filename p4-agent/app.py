import json
from pathlib import Path

import streamlit as st

from agent import TASKS
from eeg import EEGAdapter
from workflow import Workflow

st.set_page_config(page_title="Neural Critic — P4 Demo", page_icon="🧠")
st.title("Neural Critic")
st.caption("Demo mode")

with st.sidebar:
    task = st.selectbox("Task", list(TASKS))
    auto = st.checkbox("Auto-continue", value=True)
    interval = st.number_input("Reading/checkpoint interval (seconds)", min_value=1, value=8)
    with st.expander("Advanced settings", expanded=False):
        mode = st.selectbox("Mode", ["EEG-assisted", "No feedback", "Manual feedback"])
        source = st.selectbox("EEG source", ["mock", "offline_replay", "live"])
        replay_path = st.text_input("Replay JSONL path (relative to repository root)", value="reports/demo_replay.jsonl")
        lsl_stream = st.text_input("Live: LSL stream name (blank = first stream of type EEG)", value="")
        live_ckpt = st.text_input("Live: 8-channel model (relative to repository root)",
                                  value="models/eeg_alt_unicorn8.pt")
        display_latency_ms = st.number_input("Live: display latency to add to onset (ms)",
                                             min_value=0, max_value=1000, value=0)
        threshold = st.slider("Review probability threshold", 0.0, 1.0, 0.80, 0.01)
        cooldown = st.number_input("Review cooldown (seconds)", min_value=0, value=10)
        max_reviews = st.number_input("Maximum revision requests per prompt", min_value=0, value=1)
        st.caption("Settings apply on Restart. Auto-continue can change during a run.")
start = st.button("Restart")

if "workflow" not in st.session_state or start:
    if "workflow" in st.session_state:
        st.session_state.workflow.finalize_decision()
        st.session_state.workflow.log("restart")
    st.session_state.workflow = Workflow(task, mode, interval, cooldown, max_reviews,
                                         Path(__file__).parent / "logs",
                                         threshold=threshold)
    replay_file = Path(replay_path).expanduser()
    if not replay_file.is_absolute():
        replay_file = Path(__file__).resolve().parent.parent / replay_file
    backend, st.session_state.live_error = None, None
    if "live_source" in st.session_state:          # restart: stop the previous stream reader
        st.session_state.pop("live_source").close()
    if source == "live":
        try:
            from live_eeg import LSLSource, LiveUnicornPredictor
            ckpt = Path(live_ckpt).expanduser()
            if not ckpt.is_absolute():
                ckpt = Path(__file__).resolve().parent.parent / ckpt
            st.session_state.live_source = LSLSource(name=lsl_stream.strip() or None,
                                                     resolve_timeout=2.0)
            backend = LiveUnicornPredictor(st.session_state.live_source, str(ckpt),
                                           display_latency_s=display_latency_ms / 1000)
        except Exception as exc:       # no pylsl / no stream / wrong model: fall back visibly
            st.session_state.live_error = f"Live EEG unavailable: {exc}"
    st.session_state.adapter = EEGAdapter(source, replay_path=replay_file, live_backend=backend)
    for key in list(st.session_state):
        if key.startswith(("comment_", "replay_")):
            del st.session_state[key]

w = st.session_state.workflow
adapter = st.session_state.adapter
def show_prediction(prediction):
    if prediction:
        st.caption(f"Probability of perceived problem: {prediction['prob_perceived_problem']:.2f} · "
                   f"Source: {prediction['source']} · "
                   f"Quality OK: {prediction['quality_ok']}")
        if prediction["is_live"]:
            st.caption(f"LIVE EEG · stream {prediction.get('live_stream', '?')} · "
                       f"model {prediction['model_version']} · feasibility demo, not validated")
        else:
            st.caption("REPLAY - not a live reaction")
        if prediction["source"] == "mock":
            st.caption("MOCK — deterministic synthetic probabilities; no EEG was measured.")
        if "original_source" in prediction:
            st.caption(f"Recorded model source: {prediction['original_source']} · Model: {prediction['model_version']}")


@st.fragment(run_every=0.5)
def render_workflow():
    w = st.session_state.workflow
    adapter = st.session_state.adapter
    if w.mode == "EEG-assisted" and adapter.mode == "offline_replay":
        st.caption("REPLAY: EEG from a cursor-error task, not a live reaction")
        st.caption("Selected illustrative examples, not typical model behaviour or reactions to these agent steps.")
    if w.mode == "EEG-assisted" and adapter.mode == "live":
        if st.session_state.get("live_error"):
            st.error(st.session_state.live_error)
        else:
            st.caption("LIVE EEG (feasibility demo): 8-channel decoder trained on cursor-error EEG "
                       "from another headset. Scores are not validated for code or maths, and "
                       "step onset is server time, not physical screen onset.")
    with st.chat_message("user"):
        st.write("Explain how integration works." if w.task == "Explain integration" else "Write a short Python function that adds two numbers.")
    if w.current:
        # This call records server presentation, not verified physical onset.
        w.present()
    visible_steps = w.completed + ([w.current] if w.current else [])
    for step in visible_steps:
        with st.chat_message("assistant"):
            st.markdown(step["text"])
        for message in w.conversation:
            if message["step_id"] == step["step_id"]:
                with st.chat_message(message["role"]):
                    st.write(message["text"])

    if w.state == "completed":
        st.success("Complete")
    elif w.state == "responding":
        w.perform_review()
        st.rerun()
    elif w.state == "awaiting_revision_decision":
        st.markdown("**Original**")
        st.write(w.current["text"])
        st.markdown("**Proposed revision**")
        st.write(w.proposal)
        if st.button("Accept revision"):
            w.decide(True)
            st.rerun()
        if st.button("Keep original"):
            w.decide(False)
            st.rerun()
    elif w.state in ("paused_for_feedback", "awaiting_clarification"):
        if w.state == "paused_for_feedback":
            if w.mode == "EEG-assisted":
                st.write("Possible issue flagged")
            st.write("Anything Wrong?")
            yes_col, no_col = st.columns(2)
            if yes_col.button("Yes"):
                w.feedback("Yes")
                st.rerun()
            if no_col.button("No"):
                w.feedback("No")
                st.rerun()
        with st.form(f"feedback_{w.current['step_id']}", clear_on_submit=True):
            comment = st.text_input("Message", key=f"comment_{w.current['step_id']}")
            if st.form_submit_button("Send"):
                w.feedback("Submit", comment)
                st.rerun()
    elif w.state == "awaiting_answer_continue":
        if st.button("Continue"):
            w.continue_after_answer()
            st.rerun()
    elif w.state == "running":
        if w.mode == "EEG-assisted":
            if w.process_pending_prediction():
                st.rerun()
            if not w.allowed and not w.input_attempted:
                try:
                    predictions = adapter.predict_event(None, {
                        "event_id": w.current["step_id"], "step_id": w.current["step_id"],
                        "step_number": w.current["step_number"], "prompt_id": w.task,
                    })
                    if len(predictions) != 1:
                        raise ValueError("Expected exactly one prediction for this checkpoint.")
                    w.receive(predictions[0], adapter.mode)
                except (NotImplementedError, ValueError, OSError) as exc:
                    w.input_attempted = True
                    w.input_status = str(exc)
                    w.log("eeg_unavailable", reason=w.input_status)
                st.rerun()
            if w.pending_prediction is not None:
                st.caption("Replaying recorded epoch…")
            elif not w.allowed:
                st.info("Input unavailable. Retry or continue without EEG.")
                if st.button("Retry EEG input"):
                    w.input_attempted = False
                    st.rerun()
                if st.button("Continue without EEG (manual fallback)"):
                    w.manual_fallback()
                    st.rerun()
        if w.mode == "Manual feedback" and st.button("Request review"):
            w.pause()
            st.rerun()
        if st.button("Continue", disabled=not w.allowed):
            w.advance()
            st.rerun()
        if auto and w.advance(automatic=True):
            st.rerun()

    with st.expander("Developer details", expanded=False):
        st.caption("Scripted demo: supported requests are predefined, not real LLM reasoning. Generated code is never executed. An EEG flag is not proof that an answer is incorrect.")
        st.caption(f"Run {w.run_id} · {w.task} · {w.mode} · Source: {adapter.mode}")
        st.caption(f"State: {w.state} · Threshold: {w.threshold}")
        st.caption(w.input_status)
        st.caption("Replay uses simulated epoch pacing, not live acquisition.")
        st.caption("Server presentation times are not verified physical screen onset. See the README for replay mapping and synchronization limits.")
        if w.log_error:
            st.error(w.log_error)
        for step in w.completed:
            st.write(f"Step {step['step_number']}")
            show_prediction(step.get("prediction"))
        show_prediction(w.eeg_event if w.current else None)
        st.write("Current decision", w.decision)
        st.write("Completed decisions and timing", w.decisions)
        st.write("Original and final step text", w.steps[:w.index + 1])
        st.write("Task context", w.task_context)
        st.write("Applied steering", w.steering)
        st.download_button("Download completed decision records", data="\n".join(json.dumps(d) for d in w.decisions) + "\n",
                           file_name=f"{w.run_id}-decisions.jsonl", mime="application/x-ndjson")
        st.download_button("Download run log", data="\n".join(json.dumps(e) for e in w.events) + "\n",
                           file_name=f"{w.run_id}.jsonl", mime="application/x-ndjson")


render_workflow()
