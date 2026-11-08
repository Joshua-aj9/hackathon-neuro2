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
