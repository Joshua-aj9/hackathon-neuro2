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
| EEG-assisted / offline_replay | Selected README 6.2 predictions from `reports/demo_replay.jsonl`, mapped by row number to step number |
| EEG-assisted / live | Live EEG over LSL (Unicorn) scored by P2's 8-channel model. See **Live Unicorn demo** below. Without a stream it shows an error and falls back to manual |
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

The sidebar path defaults to `reports/demo_replay.jsonl`. This is P5’s three-event illustrative selection; use `reports/preds_alt.jsonl`, `reports/preds_cnn.jsonl`, or another path for other replay sequences. Relative paths resolve from the repository root. These files are read only; P4 never changes `reports/`, `eval/`, `eeg/`, `models/` or root `tests/`.

The default file contains these fixed, hand-selected IDs in this order (not random and not representative of average model behaviour):

| Agent step | Saved event ID | Default policy action |
| --- | --- | --- |
| 1 | `bnci013-s02-s1-r00-e0001` | continue |
| 2 | `bnci013-s01-s1-r01-e0046` | review |
| 3 | `bnci013-s06-s1-r00-e0004` | abstain (quality flag false) |

These are the original records, including original scores/quality flags; no evaluation labels are passed to the policy. Restart reuses this selection. Changing the file changes the sequence; the adapter does not search by score or interpret task text.

Each nonblank line must contain one valid 6.2 dictionary. Row 1 maps to task step 1, row 2 to step 2, and row 3 to step 3; select a deliberate sequence with at least three records. This is an explicit demo mapping, not evidence that the saved EEG was a response to the current text. Saved event IDs and model versions are preserved. Output `source` becomes `offline_replay`, `is_live` becomes false, and `original_source` / `recorded_is_live` retain provenance in the detailed audit log. Duplicate saved event IDs are rejected. Repeated reads for a checkpoint are stable and cannot bind the same event to another step within a run.

Developer details shows probability, source and quality. Non-live output there carries **REPLAY - not a live reaction**. Mock output additionally states that it is synthetic, not recorded EEG. Scores remain in Developer details. The main screen explicitly says **“REPLAY: EEG from a cursor-error task, not a live reaction”** and **“Selected illustrative examples, not typical model behaviour or reactions to these agent steps.”** A review also visibly says **“Possible issue flagged”**, followed by **“Anything Wrong?”**. The three supplied P2 demo records are covered by integration tests.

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

Each row includes these fields:

```text
step_id, prompt_id, step_text, predictor_source, trigger_probability,
policy_threshold, policy_action, revision_text, human_accepted_revision,
decision_time_ms, revision_time_ms, stimulus_onset_ms
```

`step_text` is the pre-revision text. `revision_text` records the proposal even if rejected. `human_accepted_revision` is true/false for Accept/Keep and null when no proposal was decided (including an interrupted review). No-feedback/manual/unavailable-input records use null probability rather than inventing a model output; their sources are `no_feedback`, `manual_feedback`, and `unavailable` respectively. EEG records retain genuine supplied scores and their selected source. P5’s current validator allows these comparison/fallback records. An unavailable prediction always finalizes as abstain even if a partial state has an allow-continue flag.

Timing uses a local monotonic clock with the step presentation call as the per-step origin:

- `stimulus_onset_ms` is **0**, the reference point for that row’s elapsed decision/revision times. It is a server presentation-call reference, not measured screen onset.
- Accepted EEG predictions add their `event_id`. Replay decisions also copy `epoch_start_ms_from_event` and `epoch_end_ms_from_event` unchanged from the prediction.
- Replay waits until elapsed time reaches the saved epoch end before applying the policy. This is **simulated playback pacing** of an already recorded epoch, not new EEG collection. There is no timestamp clamping or invented latency. A pending replay blocks Continue; fragment refreshes do not reread or duplicate the event.
- Mock has no acquired EEG epoch, so its rows omit epoch offsets; timeline epoch checks remain unavailable for mock/control records. No-feedback/manual/unavailable modes do not fabricate epoch timing.


- `decision_time_ms`: elapsed from the step presentation call to the policy decision/manual flag.
- `revision_time_ms`: elapsed from the same presentation call to availability of a proposed revision; null if none was proposed. This includes time spent reading and answering the review prompt.

`logs/<run_id>.jsonl` separately records UTC audit time, monotonic timestamps, predictions, original text, submitted feedback, clarification requests/submissions, handler responses, unsupported requests, steering applied/declined, proposals, acceptance and state transitions. `agent_call_time_ms` there measures the agent call alone. Run UUIDs appear in step IDs. Logs are gitignored (historically tracked logs are not removed by this change). `.DS_Store` and Python caches are ignored and removed from Git tracking while local copies are retained; no participant identities, secrets or raw EEG are automatically collected. Comments are stored verbatim, so do not enter identifying details or secrets. Log-write failures are visible; in-memory logs remain downloadable.

**Timing limitation:** the presentation timestamp is a Streamlit server render-call timestamp, not verified physical screen onset. Browser delivery and display refresh are unmeasured. Live EEG synchronization requires validated markers and clock alignment; these local timings do not establish physical EEG latency.

## Tests and remaining integration work

`tests/test_agent_policy.py` verifies the unchanged README policy, score validation, prediction payloads, batching, replay mapping, decision-log schema, one row per step, abstention, and the request cap. Workflow/chat tests cover the 8-second default and independent timers, immediate No, Yes waiting without a handler call, direct unchanged text forwarding, supported/unsupported steering, acknowledgment waits, deduplication, cooldown, restart, completion and timing. Streamlit AppTest checks real widget interactions and that diagnostics are confined to collapsed Developer details while advanced controls remain in the collapsed sidebar section.

Integration tests now run P5’s `validate_decision()` and `check_timeline()` on new rows produced from the supplied three-record replay, including a revision decision. The original schema checks still run. Existing historical logs are not rewritten or backfilled: rows from older app versions without onset/epoch fields still have skipped timeline checks. For new replay runs, use:

```bash
python -m eval.check_timeline p4-agent/logs/decisions.jsonl
```

A successful replay timing audit proves software ordering of the simulated playback only. Live hardware, physical screen onset and a configured external LLM remain unverified. AppTest simulates UI interactions, not real display timing.

## Live Unicorn demo (LSL)

Feasibility demo: real EEG, live, end to end. It is **not** evidence that the model detects errors in code or maths. The 8-channel decoder (`models/eeg_alt_unicorn8.pt`, `eeg_alt_tcn_ens3_v2_ch8`) was trained on observed-cursor ErrPs, using the Unicorn's 8 channels taken from a 64-channel gel system. Its cross-subject AUROC there is 0.763 (`reports/alt_unicorn8/`). It has not been validated on Unicorn hardware or on reading code.

Setup:

```bash
python -m pip install -r p4-agent/requirements-live.txt
```

1. Stream the headset with g.tec's **Unicorn LSL** app (stream type `EEG`, 250 Hz). Its first 8 channels must be Fz, C3, Cz, C4, Pz, PO7, Oz, PO8, in µV. If the stream publishes channel labels, they are matched by name instead.
2. To rehearse without the headset, run `python p4-agent/fake_unicorn_lsl.py`. It streams synthetic noise plus blinks, so its scores mean nothing.
3. Run `streamlit run p4-agent/app.py`. Under Advanced settings choose **EEG-assisted / live**, optionally fill in the stream name, then click **Restart**. Wait about 5 s before the first step: the filter needs at least 4 s of history.

What happens at each step (`p4-agent/live_eeg.py`):
1. When a step is shown, the current LSL clock time is taken as the onset.
2. The app waits until 0.6 s of post-onset EEG has arrived (about 0.7-0.9 s in testing).
3. It cuts the epoch from the last 10 s of signal using `eeg/unicorn_alt.py`: CAR, the same causal 1-10 Hz filter, and the 64 Hz grid.
4. It scores the epoch with `eeg/predict_alt.py` and passes the `is_live: true` prediction to the same policy.

Large artefacts such as blinks fail the quality check, so the policy abstains. No raw EEG is written to disk; only the prediction is logged.

Limits:
- Onset is server presentation time, not physical screen onset. Use **Live: display latency** to add a measured offset.
- The quality cutoff was learned on BNCI amplitudes. Do a dry run with the real wearer and check how often `quality_ok` is false.
- At threshold 0.80, reviews are rare: about 6% of BNCI events score that high.

Tests: `python -m pytest -q p4-agent/tests/test_live_eeg.py` (no hardware needed).
