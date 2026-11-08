# P4 — Stepwise agent and intervention

P4 consumes **probability predictions** using the shared root README sections 6.2/6.3 and applies the section 7.4 policy locally. This supersedes the previous P4-only binary-label interface. The shared README is unchanged.

The app displays one self-contained step at a time in a chat-like conversation. A review flag pauses the task with **“Anything Wrong?”**; no revision is generated until the user submits an actual request. Previous steps and messages remain visible.

The small **Demo mode** indicator identifies the scripted setup. The **Developer details** expander contains probability scores, source, quality, policy decisions, run IDs, timing, original/final text, context, logs and download buttons. It is collapsed by default. Advanced mode/source/policy controls are in a collapsed sidebar section. Simulated or replayed EEG is never described as live, and the scripted responses are not real LLM reasoning. Generated code is never executed.

## Exact commands (from the repository root)

Use your existing Python environment:

```bash
python -m pip install -r p4-agent/requirements.txt
streamlit run p4-agent/app.py
python -m pytest -q p4-agent/tests
# Only the requested policy/contract tests:
python -m pytest -q p4-agent/tests/test_agent_policy.py
```

`python -m streamlit run p4-agent/app.py` is equivalent if `streamlit` is not on PATH. Development verification used Python 3.13 and Streamlit 1.67.0. Streamlit 1.37+ is required for periodic fragments. No API key or hardware is required for mock mode.

## Available modes and demo script

Choose a task in the sidebar. In **Advanced settings**, select **Mode** and **EEG source**, then click **Restart** to apply settings:

| Mode / source | Behaviour |
| --- | --- |
| EEG-assisted / mock | Synthetic probabilities 0.10, 0.91, 0.35; confidence 0.90, quality true; no EEG measured |
| EEG-assisted / offline_replay | Saved README 6.2 predictions, mapped by JSONL row number to step number |
| EEG-assisted / live | Explicit `NotImplementedError` stub; live hardware/input is not implemented |
| No feedback | Always permits continuation; no predictor call or review button |
| Manual feedback | User presses **Request review**; same clarification and revision behaviour |

Three-step walkthrough for P5:

1. Choose **Python function**, **EEG-assisted / mock**, threshold **0.80**, request cap **1**. Step 1 continues after its reading interval, now **8 seconds** by default. Auto-continue can be disabled; manual **Continue** advances an approved checkpoint earlier.
2. Step 2 pauses with **Anything Wrong?**. **No** keeps the original and immediately displays step 3, without another reading delay. **Yes** only asks **“What do you need help with?”** and waits. Submit “Use a for loop instead.” with **Send** to receive a proposed replacement; **Accept revision** also updates the remaining example. **Keep original** rejects both the replacement and its future changes. You can also send a message directly without choosing Yes or No.
3. A question such as “Explain that more simply.” receives an answer and waits for **Continue**. Neither clarification nor this acknowledgment wait can be bypassed by auto-continue. Step 3 gets its own fresh reading interval when presented, then the full answer remains visible at completion. Open Developer details to download decision records or the detailed audit log.

Intervals start on each step's presentation call, not on run start or the previous step's completion. A 0.5-second fragment checks readiness. Accepted/kept revisions resume the current checkpoint with a fresh interval; **No** and **Continue** after an answer move straight to the next step. Restart clears interaction/context state and reloads the selected adapter; historical logs remain.

## Supported scripted requests

Messages are preserved verbatim in conversation, task context, and the audit log. Matching for these examples ignores capitalization, surrounding whitespace, and trailing `.`, `!`, or `?`:

| Submitted text | Scripted behaviour |
| --- | --- |
| “Explain that more simply.” / “How does this work?” | Short explanation of the current step; no replacement; waits for Continue |
| “Why did you divide by two?” | In the integration task, explains triangle area and the antiderivative; no replacement |
| “Use a for loop instead.” | In the Python task, proposes a loop-based version. Accept applies it and updates remaining steps; Keep rejects the proposed steering |
| “Focus on the mathematical intuition.” | In the integration task, answers intuitively and changes remaining steps to intuitive explanations; waits for Continue |
| “Please revise this step.” / “Revise this step.” | Offers the predefined clarification for that step with Accept/Keep controls |

Other messages receive an explicit **“I can’t handle that request in this scripted demo”** response and available examples. Text is never silently ignored, and an unsupported request does not rewrite anything. These are a small set of canned handlers, not general understanding. No mandatory API or paid dependency was added. A future configured agent can replace `agent.review(task, step_index, current_step, comment)`; it receives the actual current step and unchanged submitted message. Optional `steering` / `future_steps` results let the workflow retain an instruction and update only subsequent steps; proposed replacements require acceptance before those changes are applied.

## Predictor boundary: README 6.2 / 6.3

`eeg.EEGAdapter(mode, replay_path=...).predict_event(eeg, metadata) -> list[dict]` is the replaceable boundary. The workflow uses the same call for every source. It returns one prediction per epoch, with all required fields:

```json
{
  "event_id": "trial-0004-step-02",
  "source": "eeg_cnn",
  "prob_perceived_problem": 0.81,
  "confidence": 0.73,
  "quality_ok": true,
  "model_version": "eeg_cnn_v1",
  "epoch_start_ms_from_event": 0,
  "epoch_end_ms_from_event": 600,
  "inference_latency_ms": 25,
  "is_live": false
}
```

Scores must be finite numbers in [0,1]; booleans are not accepted as scores. Quality/live flags must be actual booleans. IDs, source and model version must be nonempty strings. Epoch bounds must be nonnegative and ordered; inference latency must be finite and nonnegative. Confidence semantics belong to the model owner; confidence is not inferred from probability.

The UI calls the adapter with `eeg=None` for synthetic/replay input and metadata containing `step_id`, `step_number` (1-based), `event_id`, and `prompt_id`. A batch can instead pass `metadata={"events": [metadata1, metadata2, ...]}`. If an EEG array is supplied, the adapter checks float32 `[B,C,T]` and one metadata record per epoch; it never reshapes implicitly. Mock/replay do not infer from this array.

The adapter adds `step_id` to bind the prediction to the current run-scoped checkpoint. The workflow rejects wrong-step responses, duplicate event IDs and incorrect live/source provenance. A real live implementation must additionally validate sampling rate, channel order, units, preprocessing version and synchronization against the trained model. Those hardware/model checks are not implemented by the stub.

### Replay

The sidebar path defaults to `reports/preds_alt.jsonl`; use `reports/preds_cnn.jsonl` or another file path as needed. Relative paths resolve from the repository root. These files are read only; P4 never changes `reports/`, `eval/`, `eeg/`, `models/` or root `tests/`.

Each nonblank line must contain one valid 6.2 dictionary. Row 1 maps to task step 1, row 2 to step 2, and row 3 to step 3; select a deliberate sequence with at least three records. This is an explicit demo mapping, not evidence that the saved EEG was a response to the current text. Saved event IDs and model versions are preserved. Output `source` becomes `offline_replay`, `is_live` becomes false, and `original_source` / `recorded_is_live` retain provenance in the detailed audit log. Duplicate saved event IDs are rejected. Repeated reads for a checkpoint are stable and cannot bind the same event to another step within a run.

Developer details shows probability, source and quality. Non-live output there carries **REPLAY - not a live reaction**. Mock output additionally states that it is synthetic, not recorded EEG. These diagnostics do not appear in the main conversation. Real prediction files were not supplied during implementation, so replay integration was tested with synthetic contract fixtures only.

Missing files, malformed predictions and unavailable live input are distinct from valid policy abstention. They stop the checkpoint with a visible status and **Retry EEG input** / **Continue without EEG (manual fallback)** controls. No probability is fabricated for unavailable input.

## Policy and state

`policy.decide(prob, confidence, quality_ok, threshold=0.80, min_confidence=0.60)` implements:

```python
if not quality_ok or confidence < min_confidence:
    return "abstain"
if prob >= threshold:
    return "review"
return "continue"
```

- **review:** pause with Anything Wrong?; Yes asks for clarification without invoking the handler; an explicit submitted request is required before an answer or revision.
- **continue:** permit the next step at the checkpoint interval or on manual Continue.
- **abstain:** record **“Signal unclear — continuing without review.”** in Developer details and permit the next step. This is a valid low-quality/low-confidence model response, not a claim of no perceived problem.

Probability threshold is configurable in Advanced settings. Confidence is not displayed as a metric or control. The shared decoder payload and audit logs still retain confidence, and the policy keeps its fixed default minimum of 0.60. `quality_ok` must be true to consider review. Submitted handler requests are capped per prompt/run (default **1**); Yes alone does not consume the cap. The existing cooldown (default 10 seconds) remains configurable. Invocations count whether the proposed revision is accepted or rejected; explanation/unsupported requests count conservatively too. A blocked submitted request gets a visible explanation and an explicit Continue control. Caps/cooldown never silently bypass a pause.

Persistent states are `running`, `paused_for_feedback`, `awaiting_clarification`, `responding`, `awaiting_answer_continue`, `awaiting_revision_decision`, and `completed`. Button values do not define the state. Repeated refreshes do not call the handler again, add messages, or duplicate logs. Typing alone does not submit. The original text and accepted versions remain available at completion; originals are retained in Developer details and the logs.

## Decision logs: README 6.5

`p4-agent/logs/decisions.jsonl` contains **one row per step when that step is left** (Continue/auto-advance or explicit restart). Waiting for the step to be resolved allows a single append to contain the final revision choice. Reruns do not duplicate rows. Closing the browser before leaving a step does not finalize that decision row; detailed audit events already written remain available.

Each row includes exactly these fields:

```text
step_id, prompt_id, step_text, predictor_source, trigger_probability,
policy_threshold, policy_action, revision_text, human_accepted_revision,
decision_time_ms, revision_time_ms
```

`step_text` is the pre-revision text. `revision_text` records the proposal even if rejected. `human_accepted_revision` is true/false for Accept/Keep and null when no proposal was decided (including an interrupted review). No-feedback/manual/unavailable-input records use null probability rather than inventing a model output; their sources are `no_feedback`, `manual_feedback`, and `unavailable` respectively. EEG records retain genuine supplied scores and their selected source. P5 should allow null probability for non-EEG comparison/fallback records.

Timing uses a local monotonic clock:

- `decision_time_ms`: elapsed from the step presentation call to the policy decision/manual flag.
- `revision_time_ms`: elapsed from the same presentation call to availability of a proposed revision; null if none was proposed. This includes time spent reading and answering the review prompt.

`logs/<run_id>.jsonl` separately records UTC audit time, monotonic timestamps, predictions, original text, submitted feedback, clarification requests/submissions, handler responses, unsupported requests, steering applied/declined, proposals, acceptance and state transitions. `agent_call_time_ms` there measures the agent call alone. Run UUIDs appear in step IDs. Logs are gitignored; no participant identities, secrets or raw EEG are automatically collected. Comments are stored verbatim, so do not enter identifying details or secrets. Log-write failures are visible; in-memory logs remain downloadable.

**Timing limitation:** the presentation timestamp is a Streamlit server render-call timestamp, not verified physical screen onset. Browser delivery and display refresh are unmeasured. Live EEG synchronization requires validated markers and clock alignment; these local timings do not establish physical EEG latency.

## Tests and remaining integration work

`tests/test_agent_policy.py` verifies the unchanged README policy, score validation, prediction payloads, batching, replay mapping, decision-log schema, one row per step, abstention, and the request cap. Workflow/chat tests cover the 8-second default and independent timers, immediate No, Yes waiting without a handler call, direct unchanged text forwarding, supported/unsupported steering, acknowledgment waits, deduplication, cooldown, restart, completion and timing. Streamlit AppTest checks real widget interactions and that diagnostics are confined to collapsed Developer details while advanced controls remain in the collapsed sidebar section.

The teammate's `eval/schema.py` is not present in this checkout, so its `validate_decision()` was not executed. Tests assert the supplied README fields directly. Real model predictions, live hardware, physical screen-onset timing, and a configured external LLM remain outside the demo's verified capabilities. AppTest simulates the UI; it is not a browser or hardware timing measurement.
