import streamlit as st
from agent import get_steps, get_revision

st.set_page_config(page_title="Neural Critic — P4 Demo", page_icon="🧠")
st.title("Neural Critic — Stepwise Agent Demo")
st.caption(
    "The EEG system flags a possible issue. It does not prove that the AI output is incorrect."
)

if "step_index" not in st.session_state:
    st.session_state.step_index = 0
    st.session_state.completed = []
    st.session_state.paused = False
    st.session_state.user_comment = ""

steps = get_steps()

if st.session_state.step_index >= len(steps):
    st.success("Demo complete. All steps have been completed.")
    st.stop()

step = steps[st.session_state.step_index]

st.subheader(f"Step {step['step_number']} of {len(steps)}")

for completed in st.session_state.completed:
    st.success(f"✅ {completed}")

st.info(f"⏳ {step['text']}")

if step["eeg_label"] == "error_detected" and not st.session_state.paused:
    st.session_state.paused = True

if st.session_state.paused:
    st.warning("⚠️ Agent paused. Anything wrong?")
    st.caption(
        "The EEG system detected a possible issue with this step. "
        "This does not prove the step is incorrect."
    )

    col1, col2 = st.columns(2)
    yes = col1.button("Yes")
    no = col2.button("No")

    comment = st.text_input(
        "Optional: what seems wrong?",
        value=st.session_state.user_comment,
    )

    if no:
        st.session_state.completed.append(step["text"])
        st.session_state.step_index += 1
        st.session_state.paused = False
        st.session_state.user_comment = ""
        st.rerun()

    if yes or comment:
        st.markdown("**Suggested revision**")
        st.write(get_revision(st.session_state.step_index))

        if st.button("Accept revision"):
            st.session_state.completed.append(get_revision(st.session_state.step_index))
            st.session_state.step_index += 1
            st.session_state.paused = False
            st.session_state.user_comment = ""
            st.rerun()

        if st.button("Keep original"):
            st.session_state.completed.append(step["text"])
            st.session_state.step_index += 1
            st.session_state.paused = False
            st.session_state.user_comment = ""
            st.rerun()

else:
    if st.button("Continue"):
        st.session_state.completed.append(step["text"])
        st.session_state.step_index += 1
        st.rerun()
