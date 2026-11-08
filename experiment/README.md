# P3 experiment runner

## Run from the repository root

```bash
python3 experiment/run_pilot.py
```

Press Enter to start. Read each proposed solution and answer three questions:

1. Did you notice a problem? (`y` or `n`)
2. Was the solution wrong? (`y`, `n`, or `unsure`)
3. How clear was it? (`1` = very unclear, `5` = very clear)

## Stimuli and order

`stimuli.json` contains 32 maths and Python examples. Each block of four
contains one example from each combination of objective correctness and
intended clarity. The runner shuffles within each block using seed 42.
The same seed gives the same order on repeated runs.

## Output

The runner prints the path to a temporary `events.jsonl` file at the end.
Each line records one completed trial, including the stimulus ID, objective
correctness, the viewer's three responses, and timing fields.

`participant_judged_wrong` is `null` for `unsure`. The intended clarity
label lives in `stimuli.json`. The participant's clarity rating is recorded
separately in the log.

This is a terminal-based software test. Logs use `source: software_test`.
The onset timestamp is taken after printing the text, and
`eeg_sample_index_onset` is `null`. An EEG pilot requires a display marker
synchronised to the recording clock.

## Event log codebook

`events.jsonl` contains one JSON record per completed trial.

| Field | Meaning |
|---|---|
| `event_id` | Unique ID for the displayed step. |
| `participant_id` | `test-user` for software tests. |
| `session_id` | ID shared by all trials and the metadata file from one run. |
| `trial_id` | Session ID plus the trial number in presentation order. |
| `step_index` | Always `1` because each trial displays one proposed solution. |
| `stimulus_id` | ID used to look up the prompt and intended clarity in `stimuli.json`. |
| `step_text` | Proposed solution shown to the viewer. |
| `objective_correct` | Ground-truth correctness from `stimuli.json`. |
| `stimulus_onset_utc` | UTC timestamp captured immediately after the terminal prints the solution. |
| `eeg_sample_index_onset` | `null` in software tests because there is no EEG recording. |
| `participant_noticed_problem` | `true` for yes, `false` for no. |
| `noticed_response_elapsed_ms` | Milliseconds from trial onset to the first accepted answer. |
| `participant_judged_wrong` | `true` for yes, `false` for no, `null` for unsure. |
| `judged_wrong_response_elapsed_ms` | Milliseconds from trial onset to the second accepted answer. |
| `clarity_rating_1_5` | Viewer rating from 1 (very unclear) to 5 (very clear). |
| `clarity_response_elapsed_ms` | Milliseconds from trial onset to the third accepted answer. |
| `rating_time_utc` | UTC timestamp recorded after the clarity answer. |
| `source` | `software_test` for this runner. |

All three elapsed times use the same monotonic clock and the same trial
start. Equal times are possible with automated answers. The terminal leaves
the solution visible, so the runner does not record a stimulus offset.
EEG and gaze markers require a separate synchronised recording setup.

## Session metadata

`session_metadata.json` is saved next to `events.jsonl`.

| Field | Meaning |
|---|---|
| `session_id` | Matches the session ID in the event log. |
| `participant_id` | Matches the software-test participant ID in the event log. |
| `source` | `software_test`. |
| `random_seed` | Seed used to reproduce the shuffle. |
| `block_size` | Number of stimuli in each shuffled block. |
| `planned_trial_count` | Number of trials scheduled for this run. |
| `stimulus_order` | Ordered list of stimulus IDs scheduled for display. |

A run stopped early can have fewer event rows than the planned trial count.
The validator expects a complete software-test run.

## Validate a completed test log

Run `python3 experiment/validate_log.py` followed by the quoted path to the
generated `events.jsonl`. A complete run should report
`PASS: 32 software-test trials checked.`
