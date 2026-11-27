# Neural Critic: detecting perceived errors from EEG

Built by a team of five at the Oxford Neurotech Hackathon (7–8 Nov 2026). The original build plan is kept below.

## Results: decoding error-related EEG (P2, alternative decoder)

Public dataset BNCI2015-013 (observed cursor errors, 64 channels, 6 participants). Leave-one-subject-out: each fold holds out one participant for testing; a separate validation participant is used for early stopping, Platt calibration and threshold choice. Model selection uses validation AUROC only.

| Model | Pooled AUROC | Per-participant AUROC | Balanced acc. (val threshold) |
|---|---|---|---|
| Class prior | 0.500 | 0.500 | 0.500 |
| LDA, shuffled labels (control) | 0.503 | 0.510 ± 0.044 | 0.480 |
| Shrinkage LDA | 0.752 | 0.780 ± 0.054 | 0.689 |
| Riemannian (xDAWN + tangent space) | 0.753 | 0.770 ± 0.073 | 0.690 |
| TCN, single model (3 seeds) | 0.766 ± 0.001 | 0.808 ± 0.068 | 0.718 |
| **TCN, 3-seed ensemble** | **0.778** | **0.823 ± 0.068** | **0.720** |

- The TCN is a dilated temporal convolutional network written in PyTorch (`eeg/models_alt.py`), trained with early stopping on validation AUROC (`eeg/train_alt.py`). CPU inference is about 5 ms per epoch.
- An 8-channel version (Unicorn headset layout) reaches pooled AUROC 0.763 and has a live Lab Streaming Layer input for the demo (`p4-agent/live_eeg.py`).
- Full tables, including sensitivity, specificity, PR-AUC, Brier score and ECE: `reports/alt_report.md`, `reports/alt_unicorn8/alt_report.md`.
- Scope: this shows EEG can flag observed cursor errors in held-out people (H1 below). It does not show transfer to reading AI-generated code or text (H2), or that the feedback improves an agent (H3).

## Who did what

| Part | Owner | Code |
|---|---|---|
| P1: EEGNet-style CNN decoder | Conrad (Con-TI) | `eeg/*_cnn.py`, `gpu_1_work/` |
| P2: alternative decoders (LDA, Riemannian, TCN), 8-channel model, live EEG input | Joshua Ajemiri | `eeg/*_alt.py`, `p4-agent/live_eeg.py` |
| P3: experiment runner and stimuli | Rashid Binhendi | `experiment/` |
| P4: agent demo (Streamlit) | Sina Enayati | `p4-agent/` |
| P5: evaluation, label and leakage checks, model comparison | Kojo Appiah | `eval/`, `tests/` |

## Running

Tests (111 pass on CPU): `python -m pytest -q`. To train the P2 decoders on the real data: `python eeg/train_alt.py` (`eeg/data_alt.py` shows where the dataset is expected).

Trained weights and per-trial predictions are not included: the dataset licence (CC BY-NC-ND 4.0) does not allow redistributing derivatives. Training regenerates them locally.

---

# Neural Critic — Implicit Brain Feedback for AI Agents

> **Hackathon build plan · Team of five · Two GPUs, three CPU-only machines**
>
> An EEG-first system that detects when a person *perceives* an AI-generated step as problematic, and uses that signal to ask the agent to reconsider its work. The longer-term goal is to turn such implicit feedback into preference data for improving AI outputs that are difficult to score automatically (clarity, intuitiveness, naturalness).

**Project status:** Proposed research prototype. No claims of reliable real-time EEG → LLM-error detection until experimentally demonstrated.

## TL;DR

We will build a stepwise AI assistant that displays code, mathematical reasoning, or explanations; a neural decoder estimates whether the viewer experienced an error-related response; and an intervention policy decides whether to continue or ask the assistant to revise that step. We will test whether EEG adds predictive value over simple baselines (a button, gaze/reading time, random interruptions, and no intervention). If time permits, we will convert *validated* feedback into pairwise preferences for a small, offline preference-learning demonstration.

**The crucial research distinction:** EEG does not reveal ground-truth correctness. It may reflect surprise, noticed error, comprehension difficulty, salience, or artefacts. We aim to infer **human-perceived friction**; objective correctness and subjective clarity are measured separately.

**MVP in one sentence:** Train an actual model on real error-related EEG, display a checkpointed agent workflow, and demonstrate an evaluated, clearly labelled *offline replay* or live pilot in which neural scores can request a revision.

---

## 1. Motivation and idea

Conventional agents are evaluated using unit tests, formal verification, answer matching, or explicit human ratings. These miss qualities like:

- “This proof is technically valid but impossible to follow.”
- “This code will probably work but is unnecessarily convoluted.”
- “Something about this step looks wrong, even though I can't explain why immediately.”
- “The explanation made a surprising jump in logic.”

Humans often experience a reaction before they formulate a comment. EEG error-related potentials (ErrPs), language-related responses, and other time-locked EEG features might provide a **weak, implicit, noisy** supervision channel. Eye tracking can help determine *what* the viewer was looking at when the reaction occurred.

### Three progressively stronger hypotheses

| Level | Hypothesis | Evidence required |
|---|---|---|
| H1 — EEG decoding | EEG distinguishes perceived error vs expected/correct events in a controlled task. | Held-out real-EEG classification > appropriate baseline. |
| H2 — Task transfer | A decoder detects human-perceived problems when viewing AI code, explanations, or math. | New, event-locked and explicitly labelled on-task pilot data. |
| H3 — Agent improvement | Neural feedback improves final outputs or user ratings under controlled comparison. | Same prompts, comparable revision budget, held-out real participants/tasks. |

**Do not claim H2 from H1, or H3 from H2.** A cursor-based ErrP dataset proves neither text-reading transfer nor AI improvement.

### Longer-term vision

An implicit human preference channel could produce training examples of the form:

```text
(prompt, initial_step, revised_step, perceived_problem_score,
 explicit_rating, confidence, viewer_context)
```

With enough high-quality, independently validated comparisons, these could train a preference model or support DPO-style fine-tuning. This is a **stretch goal**, not necessary for the hackathon MVP.

---

## 2. Scope and hard decisions

### Core objective

**Binary event-level classification:** Given an EEG epoch aligned to a known displayed event, estimate the probability that the observer *noticed an error/problem*.

\[
q_\phi(X_{[t_0,t_0+\Delta]}) = P(\text{perceived problem}\mid \text{EEG epoch})
\]

Use model scores with calibrated confidence and a conservative threshold. The system can **request a review**; it must not assert that the LLM is objectively wrong.

### Agent policy

1. Generate a **self-contained step** (a function, proof paragraph, or explanation sentence).
2. Display it and log the exact presentation timestamp `t0`.
3. Capture or replay the associated EEG epoch; optionally log gaze and explicit button ratings.
4. Run the EEG decoder; if confidence and safety checks pass, flag the step.
5. Ask the agent to verify or rewrite that step; then show the revised version.
6. Log the outcome and human assessment for evaluation.

**No per-token interruption.** Human cognition and EEG decoding occur after stimulus presentation. We intervene at step/checkpoint granularity, not at subsecond token-generation time.

### Must-have / should-have / future

| Tier | Deliverable | Acceptable demonstration |
|---|---|---|
| **P0 / essential** | One trained EEG binary decoder on **real** data | Subject/group-held-out balanced accuracy, AUROC, confusion matrix. |
| **P0 / essential** | Stepwise AI agent with pause/revise interface | Works with a mock detector using the exact same API as the real one. |
| **P0 / essential** | End-to-end hook-up | Agent consumes real decoder predictions on actual held-out EEG events, or honest offline replay. |
| **P0 / essential** | Rigorous comparison & provenance | EEG vs majority/random/feature-based baselines; source and split documented. |
| P1 / desirable | Small controlled code/math reading pilot | EEG and explicit judgments time-locked to shown steps. |
| P1 / desirable | Eye tracking / gaze conditioning | Better localisation of the viewed step; gaze-only baseline. |
| P1 / desirable | Revised-step outcome comparison | Objective checks plus human ratings, paired by prompt. |
| P2 / stretch | Neural-derived preference pairs | Pairs validated by explicit judgments, uncertainty-filtered. |
| P2 / stretch | Preference-model or LLM fine-tuning | Small controlled experiment, comparison to explicit-feedback baseline. |

### Out of scope for the MVP

- Diagnosing health conditions or inferring protected traits.
- Claiming the model reads minds, detects all hallucinations, or infers truth.
- Fully autonomous agent interruption without confirmation or conservative limits.
- Collecting neural data covertly, or storing identifiable raw EEG without consent.
- Large-scale LLM fine-tuning that steals time from a working neural-decoding demonstration.

---

## 3. Scientific background and prior art

### Error-related potentials (ErrPs)

ErrPs are EEG responses associated with detecting or observing errors. They have been investigated for correcting or adapting brain–computer interfaces, including systems in which people merely monitor an autonomous cursor or robot. Their timing, shape, and generalisability depend on task, participant, and recording setup. In a robot-control study, asynchronous ErrP detection was demonstrated online, but that does **not** directly establish decoding errors in prose or mathematics.

### Why text/code/math is a new task

Reading code and explanations may evoke surprise, semantic processing, syntactic reanalysis, attentional shifts, and ocular artefacts. EEG components sometimes described as N400/P600-like signals are **not** universal labels of correctness or readability. We should experimentally separate:

- **Objective validity:** actually correct or incorrect, independently verified.
- **Perceived error:** viewer actively noticed something wrong.
- **Comprehension/clarity:** viewer found it intuitive or difficult.
- **Unexpectedness:** surprising but potentially correct.
- **Artefact:** blinks, muscle tension, motion, display transitions.

These may overlap. Our pilot should label them separately rather than call everything an “ErrP.”

### Starting resources (verified entry points)

- **BNCI2015-013 — observed-cursor ErrP EEG:** [MOABB dataset loader](https://moabb.neurotechx.com/docs/generated/moabb.datasets.BNCI2015_013.html) and [NEMAR listing](https://www.nemar.org/dataset/nm000168). Six subjects, 64 EEG channels, 512 Hz, correct/error monitoring events. MOABB exposes `BNCI2015_013`; inspect annotation mapping and raw-event codes before assigning error labels. The NEMAR archive is several GB; download a subset first. **Check licence terms** (listed as CC BY-NC-ND 4.0 on NEMAR) before redistribution or publication of derivatives.
- **Foundational ErrP paper:** [Chavarriaga & Millán, 2010](https://doi.org/10.1109/TNSRE.2010.2053387).
- **Online intervention precedent:** [Online asynchronous decoding of ErrPs during robot control, 2019](https://www.nature.com/articles/s41598-019-54109-x).
- **Tooling:** [MNE-Python](https://mne.tools/stable/), [MOABB](https://moabb.neurotechx.com/), [Braindecode](https://braindecode.org/), [PyTorch](https://pytorch.org/).

**Dataset caution:** MOABB documentation may use generic `Target`/`NonTarget` labels. Validate what corresponds to **observed error** in the original protocol; do not blindly map `Target=error` without checking.

---

## 4. System design

```mermaid
flowchart LR
    A[Prompt / task] --> B[Checkpointed LLM agent]
    B --> C[Display one step]
    C --> D[Timestamped stimulus event]
    D --> E[EEG epoch / replay]
    C --> F[Optional gaze & explicit rating]
    E --> G[Neural decoder]
    F --> H[Decision policy]
    G --> H
    H -->|continue| B
    H -->|request review| I[LLM self-check / rewrite]
    I --> J[Display revision]
    D --> K[Event log & evaluation]
    G --> K
    H --> K
    J --> K
```

### Data lifecycle and causality

- The EEG **input** is recorded from the **human observer**, not the LLM.
- The presentation event must occur **before** the EEG response; no leakage from later explicit ratings or agent revisions into the online predictor.
- The EEG model outputs a **probability**, not a truth claim.
- The action policy can review a step, but a review request is not itself evidence that a step was wrong.
- Human subjective feedback is retained as a separate evaluation signal.
- In a replay demo, clearly show that the EEG came from a **different, previously recorded cursor task** and does not represent a live reaction to the LLM unless the recorded data actually came from the LLM experiment.

### Pipeline variants

**Option A — safest fast demo:** Real public ErrP data → classifier → held-out EEG event replay → checkpointed agent intervention. This proves engineering integration plus H1, **not** transfer to code/math.

**Option B — stronger hackathon result, if equipment works:** Collect consented on-task EEG while a participant views known-valid/known-invalid coding or math steps; evaluate classifier and agent on this domain (H2 and, if feasible, a small H3 pilot).

**Option C — no usable EEG hardware:** Use the public real-EEG dataset for neural modelling, mock the live detector for UI, and label the connection as a simulation. Do not fabricate neural evidence.

---

## 5. Five-person parallel ownership plan

**Everyone can start immediately.** There are no blocking dependencies at the start. We freeze interface contracts (Section 6), give every role a mock fixture, and let each owner operate independently. Each person owns one directory and one deliverable. **GPU 1 and GPU 2 do not share a training process, model checkpoint, or download cache.**

| Person | Hardware | Independent workstream | Final artifact | MVP acceptance test |
|---|---|---|---|---|
| **P1 — EEG Decoder A** | **GPU 1** | Public ErrP ingest + time-domain CNN/EEGNet | `models/eeg_cnn.pt` + `reports/cnn_metrics.json` | Predicts on held-out real EEG events; saved preprocessing. |
| **P2 — EEG Decoder B** | **GPU 2** | Independently ingest same public dataset + spectral/TCN alternative | `models/eeg_alt.pt` + `reports/alt_metrics.json` | Independently evaluated alternative and calibrated probabilities. |
| **P3 — Experiment & Data** | **CPU only** | Stimuli, event logger, consent, on-task pilot, optional gaze | `data/pilot/events.jsonl` + capture script | Correct event timestamps; known-valid/invalid stimuli and explicit judgments. |
| **P4 — Agent & Intervention** | **CPU only** | Agent checkpoints, revision prompts, app UI, mock/real decoder adapter | `app/` + `agent/` | Full 3-step agent demo with injected scores; review/continue works. |
| **P5 — Evaluation & Integration** | **CPU only** | Contract tests, baseline metrics, reproducibility, demo evidence | `eval/` + `reports/summary.md` | Tests pass with mock outputs; can compare real model outputs as delivered. |

### P1 — GPU 1: Time-domain ErrP classifier

**Mission:** Deliver a defensible EEG decoder without waiting for anyone else.

- [x] Set up own Python environment (`torch`, `mne`, `moabb`, `numpy`, `sklearn`).
- [x] Load a small subject subset of BNCI2015-013 through MOABB. Validate event semantics from raw event codes and paper.
- [x] Record channels, sampling rate, event IDs, class counts, and subject/session group IDs.
- [x] Create event-locked epochs (initial exploratory window: roughly 0–0.6 s after event, subject to actual event annotation and data availability).

GPU 1's initial subject-1 inventory is complete: 20 recording blocks, 64 EEG channels at 512 Hz, and 1,044 event-locked exploratory epochs (809 correct, 235 error) from 0–0.6 s. The P1 model uses the shared six-subject event set and split rules in `eeg/data_alt.py`: causal 1–10 Hz filtering on continuous recordings, common-average reference, decimation to 64 Hz, 38 samples per epoch, stable channel order, and standardisation fitted on each fold's training subjects only. Nyquist is explicitly checked before decimation: the 64 Hz output has a 32 Hz Nyquist, the 10 Hz filter corner is constrained below 40% of that, and the default filter is 44.1 dB down at 32 Hz. Configurations that fail the cutoff or 30 dB attenuation guard are rejected, preventing unfiltered high-frequency activity from folding into the EEG band. Raw codes 5/10 map to correct (0), 6/9 to error (1); other codes are excluded. The six-fold LOSO training and held-out evaluation are complete; see `reports/cnn_metrics.json` and `reports/cnn_report.md`.

The Python 3.12 environment is `gpu_1_work/.venv312` and uses the installed PyTorch 2.4.0+cu124 on the RTX 4060. To fetch/preprocess data and generate `data/processed/labels.csv`, `data/processed/epochs.npz`, and `reports/cnn_data_manifest.json` without training:

```powershell
.\gpu_1_work\.venv312\Scripts\python.exe eeg\train_cnn.py --prepare-data-only --verbose
```

To reproduce the six LOSO folds, observe validation progress (printed every 10 epochs), and rerun shrinkage-LDA/majority baselines in the terminal:

```powershell
.\gpu_1_work\.venv312\Scripts\python.exe eeg\train_cnn.py --verbose
```

The six-subject data preparation is cached under `gpu_1_work/data`; `data/processed/labels.csv`, `data/processed/epochs.npz`, and `reports/cnn_data_manifest.json` are ready. The completed run generated `models/eeg_cnn.pt`, `models/cnn_metadata.json`, `reports/cnn_metrics.json`, `reports/cnn_report.md`, held-out `reports/preds_cnn.jsonl`, and the optional target-joined `reports/preds_cnn_with_targets.csv`. Pooled held-out EEGNet AUROC is 0.755; shrinkage-LDA AUROC is 0.752. At threshold 0.5, EEGNet balanced accuracy is 0.649 (sensitivity 0.383, specificity 0.915); fold-specific validation thresholds raise pooled balanced accuracy to 0.687. Data and model outputs are local/ignored as appropriate; do not redistribute the CC BY-NC-ND dataset or its derivatives.
- [x] Apply training-only preprocessing: stable montage/order, notch as appropriate, mild bandpass, standardisation fitted on training data; no post-event future beyond defined window.
- [x] Start with shrinkage-LDA/logistic regression on flattened or engineered ERP features as a sanity check.
- [x] Train EEGNet or compact temporal CNN with class-weighted cross-entropy if the classes are imbalanced.
- [x] Split by subject or recording group; use internal validation for hyperparameters. Do not allow windows from the same trial into multiple splits.
- [x] Record balanced accuracy, AUROC, PR-AUC, sensitivity, specificity, confusion matrix, and inference latency.
- [x] Calibrate probabilities using validation-only Platt/temperature scaling if there is enough data.
- [x] Export weights and an inference wrapper implementing the shared `predict_event()` contract.
- [x] Save a short report explaining observed error labels, class imbalance, split, and any limitations.

**Deliver:** `models/eeg_cnn.pt`, `models/cnn_metadata.json`, `reports/cnn_metrics.json`, `eeg/predict_cnn.py`.

**Independent-start strategy:** P1 downloads and preprocesses the dataset *within P1's own folder*. No dependency on P3's live capture pipeline.

**Stop rule:** After one runnable baseline and one CNN, stop broad tuning; produce a reproducible inference artifact.

### P2 — GPU 2: Independent alternative decoder + calibration

**Mission:** Challenge P1's modelling assumptions and provide a stronger model or ensemble candidate.

- [ ] Independently load a subset of the same public data; use the **same shared split specification** (not necessarily the same physical files).
- [ ] Implement a spectral/ERP baseline: band-limited time samples, window statistics, wavelet or time-frequency features, or tangent-space features + a linear classifier.
- [ ] Train a TCN, compact multiscale 1D CNN, or CNN with attention; prefer a model distinct from EEGNet.
- [ ] Explore whether event-aligned temporal pooling or class-weighted sampling helps more than model size.
- [ ] Test whether predictions are stable across modest changes in preprocessing and random seed.
- [ ] Save calibration curves/Brier score or expected calibration error, not accuracy alone.
- [ ] Inspect performance by participant/session; identify likely distribution shift.
- [ ] Measure inference time on CPU to decide if the trained alternative can run in the demo.
- [ ] Export the best alternate model in the exact same prediction interface as P1.
- [ ] Optionally compare an ensemble of the two decoders **only after** both models are available; this is a stretch, not a dependency.

**Deliver:** `models/eeg_alt.pt`, `models/alt_metadata.json`, `reports/alt_metrics.json`, `eeg/predict_alt.py`.

**Independent-start strategy:** No need to wait for P1. Use fixed event/label semantics and the split seed written below; if data-loader conventions differ, report and reconcile before final comparison.

**Stop rule:** Ship a working alternative even if it loses to EEGNet. A credible baseline is scientifically valuable.

### P3 — CPU: Human experiment, stimuli, logging, and sensor integration

**Mission:** Make the implicit-feedback hypothesis testable on the *actual* task domain, without building the classifier.

- [ ] Write 20–40 very short code/math/explanation stimuli, with verified objective status (correct vs intentionally incorrect).
- [ ] Cross these with readability where possible: **clear/correct**, **unclear/correct**, **clear/incorrect**, **unclear/incorrect**.
- [ ] Balance stimulus length and visual formatting; avoid trivial artifacts (red squiggles, syntax highlighting, obviously different line counts).
- [ ] Create a deterministic randomised presentation order and a pre-experiment instruction screen.
- [ ] Timestamp each stimulus onset, end, button response, gaze fixation (if present), and EEG stream marker against a shared clock.
- [ ] Ask after each stimulus: “Did you notice a problem?”, “Was it objectively wrong?” (participant judgment), and “How clear was it?” Collect ground-truth correctness separately from verified test cases.
- [ ] Include genuinely correct but unexpected examples, to test surprise vs error.
- [ ] If EEG hardware is available and consented: record a small pilot; verify channel quality, signal timing, sampling rate and EEG marker consistency.
- [ ] If a Tobii device is available: record gaze/reading location as an optional signal, not a dependency.
- [ ] If no hardware: ship stimuli, event protocol, validation tool and simulated timestamps, clearly marked as **test fixtures**; don't invent human EEG.
- [ ] Export session-level metadata and a complete codebook for labels and timestamps.
- [ ] Ensure participants consent; avoid diagnosis or sensitive personal inference. Establish a delete-on-request process.

**Deliver:** `experiment/stimuli.json`, `experiment/run_pilot.py`, `experiment/README.md`, `data/pilot/events.jsonl` (if collected).

**Independent-start strategy:** Can build the trial runner with mock EEG streams and real button events immediately; no model is needed.

**Stop rule:** If hardware synchronisation is not working after the first attempted pilot, switch to stimulus/label collection and log the blocker rather than consuming the hackathon.

### P4 — CPU: Agent, stepwise UX, and intervention control

**Mission:** Deliver an end-to-end working product irrespective of EEG hardware/model readiness.

- [ ] Build an agent that generates in **discrete steps**, not a free-running continuous token stream.
- [ ] Support two prompt domains: (a) short Python function/refactor and (b) simple mathematical explanation.
- [ ] Provide a local deterministic **scripted agent** for demo stability; optional external LLM adapter if an API is already configured.
- [ ] Display one step at a time with a prominent “Continue / Review” status and precise event timestamps.
- [ ] Implement `predict_event()` as a replaceable adapter: `mock`, `offline_replay`, `live` (live only if P3 hardware works).
- [ ] Implement configurable policy: threshold, minimum data quality, refractory period, maximum revisions, confidence abstention.
- [ ] On high neural score, prompt the agent to **verify or rewrite** without asserting a mistake; let the observer accept/decline.
- [ ] Show model confidence and limitations transparently; avoid “brain says code wrong.”
- [ ] Log step ID, response, timing, model source, score, intervention, agent revision, and user decision.
- [ ] Provide a “No EEG / control” mode and a “Manual feedback” mode for comparisons.
- [ ] Add tests proving a positive mock score invokes review and a negative score continues.

**Deliver:** `app/`, `agent/`, `tests/test_agent_policy.py`, one demo recording or screenshot sequence.

**Independent-start strategy:** Build against the canonical JSON fixture and fake probabilities from day one. Replace adapter late without modifying UI code.

**Stop rule:** Reliable scripted 3-step demo takes precedence over fragile live agent/tool integrations.

### P5 — CPU: Evaluation, comparison, and integration

**Mission:** Ensure the project has defensible evidence and that all independent outputs snap together.

- [ ] Create canonical schemas and fixtures from Section 6, with schema validation and synthetic dummy epochs *only for software tests*.
- [ ] Build split tooling using `subject_id` (and trial/session grouping), locking the evaluation identities before running models.
- [ ] Implement naive baselines: class-prior predictor; logistic regression / shrinkage LDA using EEG features (CPU); optional gaze-only / response-time predictor when available.
- [ ] Implement subject-level bootstrap confidence intervals, balanced accuracy, confusion matrix, AUROC, sensitivity, specificity, and false interruptions per minute.
- [ ] Implement paired agent comparison on fixed prompts: no feedback, random feedback (same number of interruptions), explicit button feedback, EEG feedback.
- [ ] Create event timelines to detect leakage (stimulus shown before EEG epoch, ratings after EEG epoch, revision after decision).
- [ ] Ensure that any result from a cursor ErrP dataset is reported **separately** from on-task code/math results.
- [ ] Build automated contract tests with mocked model outputs, so integration can proceed before GPU models arrive.
- [ ] When P1/P2 artifacts arrive, run the exact shared test set and generate a comparison report.
- [ ] Quantify inference latency and intervention frequency at selected probability thresholds.
- [ ] Own final demo script, fallback demo, readme claims, limitations, references, licences, and reproducibility checklist.
- [ ] If time remains, prepare a preference-pair extraction script using only consented data and confident/explicitly supported labels.

**Deliver:** `eval/`, `tests/test_contract.py`, `reports/summary.md`, `reports/figures/`, demo checklist.

**Independent-start strategy:** All metrics, policies, and reporting run first on deterministic fixtures. P5 must not wait for GPU results to build tests.

**Stop rule:** Finish the metrics table and one end-to-end demo before adding new comparisons.

---

## 6. Frozen interface contracts (agree once, then work independently)

These interfaces are the key to parallel progress. Any worker may internally represent data differently, but delivered outputs must follow this convention.

### 6.1 EEG epoch tensor

```python
# numpy float32, shape [batch, channels, time]
eeg_epochs.shape == (B, C, T)
# channels have a fixed, explicitly documented order
# sampling rate and units live in metadata
```

Epochs are time-locked to a **known observed event**. Do not shift a window to make labels easier to predict. Channel order, reference, units (volts vs microvolts), bandpass, and training-fitted normalisation must travel with the model checkpoint.

### 6.2 Canonical prediction payload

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

`confidence` is a calibration/quality field defined by the owner, **not** necessarily the same as `prob_perceived_problem`; the exact meaning must be in model metadata. `is_live=false` is mandatory for replayed public data. Never present model scores as proven code-error probabilities.

### 6.3 Inference function

```python
def predict_event(
    eeg: "np.ndarray",   # [B,C,T] float32
    metadata: dict
) -> list[dict]:
    """One prediction dict per epoch; never needs raw event labels."""
    ...
```

The caller must explicitly validate the expected sampling rate, electrode order, units and preprocessing version; do not silently reshape incompatible sensors. Training and inference must use exactly the same learned transforms.

### 6.4 Trial / event log (`events.jsonl`)

One JSON object per display event, for example:

```json
{"event_id":"trial-0004-step-02","participant_id":"p01","session_id":"s01","trial_id":"trial-0004","step_index":2,"stimulus_id":"math-014","step_text":"...","objective_correct":false,"stimulus_onset_utc":"2026-11-07T12:00:00.100Z","eeg_sample_index_onset":104000,"participant_noticed_problem":true,"clarity_rating_1_5":2,"rating_time_utc":"2026-11-07T12:00:02.500Z","source":"live_pilot"}
```

`objective_correct` and explicit ratings are **evaluation labels**, not inputs to the EEG decoder at inference. Use relative-monotonic timestamps for precise latencies, with UTC timestamps only for audit and cross-system mapping. Event logs should use pseudonymous participant IDs and should not contain secrets or API keys.

### 6.5 Agent step and decision schema

```json
{
  "step_id": "trial-0004-step-02",
  "prompt_id": "math-014",
  "step_text": "...",
  "predictor_source": "offline_replay",
  "trigger_probability": 0.81,
  "policy_threshold": 0.80,
  "policy_action": "review",
  "revision_text": "...",
  "human_accepted_revision": null
}
```

### 6.6 Shared split specification

```yaml
seed: 42
primary_evaluation: leave_one_subject_out
within_subject_exploration: grouped_by_trial_or_session
never_split_across: [same_trial, overlapping_epoch]
model_selection: training_subjects_only
held_out_subjects: never_used_for_hyperparameter_tuning
```

A leave-one-subject-out split is a strong generalisation test but may be noisy with only six public-dataset subjects. Report per-subject scores and uncertainty. Where within-subject calibration is used, declare calibration size and exclude those samples from test scoring.

### 6.7 Mock fixture (must work from hour zero)

```python
import numpy as np

rng = np.random.default_rng(42)
X_fake = rng.normal(size=(4, 64, 307)).astype("float32")
# SOFTWARE TEST DATA ONLY. Never report metrics on these fake epochs.
mock_probs = [0.07, 0.89, 0.42, 0.92]
```

Every CPU stream uses this fixture for development; every GPU stream exports the same eventual interface. The sample count `307` is illustrative and must not override the real data's event/window timing.

---

## 7. Concrete model and experiment details

### 7.1 Data preparation

1. Obtain permission-compatible **real EEG** (public dataset or consented live session).
2. Inspect original event definitions and the paper, particularly mapping of correct/error events.
3. Define an event-aligned time window **before evaluating labels**; consider several windows only on validation data.
4. Filter continuous EEG rather than separately filtering tiny epochs where possible; avoid filter-edge artefacts.
5. Use one consistent channel order and sampling rate (e.g., downsample after adequate antialias filtering).
6. Remove or flag extreme artefacts and bad channels; document any rejected trial counts by class.
7. Fit per-channel standardisation or covariance alignment on **training data only**. If calibrating a new person, use a separately designated calibration segment.
8. Group train/validation/test by subject or recording, keeping overlapping epochs together.
9. Maintain class proportions and explicit event metadata.
10. Preserve a reproducible manifest with source, consent/licence, split seed, processing version, and hashes.

### 7.2 Model choices

**P1 time-domain model:** EEGNet or a compact temporal CNN with `Conv1d` or EEG-specific temporal + depthwise spatial convolutions. Inputs `[B,C,T]`, outputs two logits. Use AdamW, conservative dropout, early stopping by validation loss; log class-balanced metrics.

**P2 alternative:** spectral/temporal convolutional network; compare with shrinkage LDA or logistic regression on event-related temporal features. Bigger architectures are not automatically preferable with six subjects.

**Loss for binary labels:**

\[
\mathcal L_\text{BCE}= -\frac1N\sum_i [w_+ y_i \log p_i+w_-(1-y_i)\log(1-p_i)].
\]

Prefer class-weighted BCE or weighted sampling if imbalance is substantial, not both automatically. Calibrate probabilities using out-of-fold or validation predictions. Keep an explicit **abstain** outcome for artefact-contaminated or out-of-distribution epochs.

**Caution:** Training only on cursor ErrPs yields a **cursor ErrP decoder**. It does not justify calling predictions on code/math examples valid unless independently evaluated on code/math EEG.

### 7.3 On-task data collection (if sensor available)

Stimuli should cross *objective correctness* with *clarity* as much as possible:

| Stimulus type | Objectively correct? | Intended clarity | Purpose |
|---|---|---|---|
| A | Yes | Clear | Control |
| B | Yes | Confusing | Subjective cognitive friction |
| C | No | Clear-looking | Subtle mistakes |
| D | No | Confusing | Error + high cognitive load |

Do not assume a participant correctly detects all incorrect examples. Collect **their noticed-error response** separately. Include catch trials; randomise order within balanced blocks; avoid using uncorrected display timings. If measuring gaze, record fixation on specific rendered line before interpreting a temporally nearby EEG response.

**Pilot target:** A small number of high-quality, event-locked examples is better than hundreds of unsynchronised examples. A single-person demo is a feasibility test, not evidence of population generalisation.

### 7.4 Intervention policy

```python
def decide(prob_problem, confidence, quality_ok, threshold=0.80):
    if not quality_ok or confidence < 0.60:
        return "abstain"
    if prob_problem >= threshold:
        return "review"
    return "continue"
```

For a live system add a refractory period and cap the number of revisions per prompt. Tune thresholds on validation data to balance missed errors against false interruptions. *Never* use held-out test examples to choose threshold.

### 7.5 Revision prompt

> Review the previous step for correctness, hidden assumptions, unnecessary complexity, and clarity. If a problem exists, revise only that step and explain the change. If the original step is valid, retain it and briefly justify why. Do not assume feedback implies an error.

For code: evaluate with unit tests. For maths: independently check selected claims or use problems with known solutions. For subjective clarity: collect blinded human ratings from a different evaluator where feasible.

### 7.6 Preference learning (stretch)

A single EEG alert is **not** a clean preference pair. To create candidate preference data:

1. Present initial and revised outputs in randomised order to a participant.
2. Obtain explicit clarity/correctness ratings or preference choices.
3. Record EEG-derived friction scores during each presentation, accounting for reading order, duration, and task context.
4. Check whether neural preference scores correlate with explicit preferences on held-out prompts or people.
5. Build pairs only above a confidence threshold and after de-duplication; include ambiguous cases as abstentions.
6. If a GPU becomes available after the MVP, fit a small reward/preference model **or** run small LoRA/DPO fine-tuning; compare against same-size explicit-feedback and random-pair baselines.

This is the ambitious research direction, not a promised MVP outcome.

---

## 8. Evaluation: the evidence we must show

### 8.1 Neural decoder metrics

- **Balanced accuracy**: primary quick metric for imbalanced correct/error events.
- **AUROC and PR-AUC**: ranking performance; report error-class prevalence for PR-AUC.
- **Sensitivity / specificity**: ErrP detection rate vs false alarms.
- **Calibration**: Brier score, reliability plot; abstention frequency.
- **Runtime**: mean and p95 inference latency, excluding vs including epoch acquisition time.
- **Robustness**: subject-level test results; per-session analysis; artefact ablation when possible.

Baselines: class-prior constant model; shrinkage-LDA / logistic regression; shuffled-label sanity test; alternative architecture. Cross-subject evaluation must not be conflated with within-subject validation.

### 8.2 Agent metrics

| Metric | Definition | Why |
|---|---|---|
| Final task accuracy | Unit tests, reference answers, or independent adjudication | Avoids equating reaction with truth. |
| Human-rated clarity | Blind ratings of final output | Targets ill-defined quality. |
| False interruptions | Reviews triggered on valid/acceptable steps per minute or step | Real usability cost. |
| Useful revision rate | Fraction of reviews that improve objective/subjective score | Tests the intervention. |
| End-to-end latency | Stimulus onset → usable decision → revision | Demonstrates feasibility. |
| Additional cost | Tokens and wall-clock per completed task | Ensures benefits aren't from unlimited retries. |

**Critical controls:** equal prompt distribution, comparable LLM revision budgets, random intervention baseline (matched frequency), explicit user button baseline, and if available gaze-only/reading-time feedback. Separate *the decoder detecting an event* from *the agent improving its answer*.

### 8.3 Three claims we may honestly make

- **“We trained an ErrP model on a real public EEG dataset”** if P1/P2 results are actually completed.
- **“We integrated neural predictions into an agent review policy”** if the adapter works and provenance is disclosed.
- **“We improved on-task AI quality using EEG”** **only** after collecting on-task EEG and a properly controlled quality comparison. A replay alone is not enough.

### 8.4 Failure modes and tests

| Failure mode | Diagnostic | Mitigation |
|---|---|---|
| Model predicts subject identity, not perceived errors | Leave-one-subject-out scores collapse | Group splits; calibration; smaller model. |
| Eye blinks masquerade as errors | EOG/blink-aligned ablation | Artefact measures; compare gaze-only baseline. |
| EEG model overreacts to surprising correct work | Correct-but-unexpected controls | Model separate error vs difficulty responses. |
| Wrong event timestamps | ERP peak disappears under averaging | Hardware event markers and clock test. |
| Dataset labels mapped backwards | Confusion matrix and trial inspection | Audit raw annotations against original study. |
| Transfer from cursor → code fails | On-task held-out pilot | Claim task-domain limitation; do not fabricate adaptation. |
| Agent improves only because it is allowed another pass | Equal-revision random baseline | Matched-intervention evaluation. |
| Data leakage through overlapping epochs | Repeated trial IDs across splits | Subject/trial-disjoint splits. |
| Tiny data yields unstable estimates | Very wide confidence intervals | Per-subject reporting, leave-one-subject-out, no inflated claims. |
| No EEG hardware / drivers | Pilot stream cannot record cleanly | Public real-EEG replay; simulated UI visibly labelled. |

---

## 9. Fast schedule — five independent lanes

**Target: a working result within ~5 hours of focused hackathon time.** This is a prioritisation plan, not a promise of model quality or completion time. If there is less time, stop at the earliest usable demo.

| Timebox | P1 GPU1 | P2 GPU2 | P3 CPU | P4 CPU | P5 CPU |
|---|---|---|---|---|---|
| **0–30 min** | Dataset loader + labels | Independent loader + baseline | Stimuli + markers | UI mock + agent steps | Schemas, fixtures, metric harness |
| **30–90 min** | ERP baseline + CNN start | Spectral baseline + TCN start | Consent + test recording or scripted trials | Working checkpoint/review loop | Split tests, dummy evaluation reports |
| **90–180 min** | Evaluate, save checkpoint | Evaluate, calibrate, save | Collect pilot if possible; validate timestamps | Finish UI + replay adapter | Baseline comparison + leakage audit |
| **180–240 min** | Final inference wrapper | Final inference wrapper | Deliver pilot or documented hardware fallback | Integrate any valid model output | Integrate metrics, make plots |
| **240–300 min** | Fix only critical issues | Fix only critical issues | Verify provenance | Rehearse demo | Final claims/report/slide evidence |

### Mandatory checkpoints

- **Checkpoint 1:** Mock UI runs, contracts validate, EEG dataset's event semantics confirmed.
- **Checkpoint 2:** At least one real EEG model or established CPU feature-based classifier produces held-out metrics.
- **Checkpoint 3:** The agent invokes the same predictor interface in mock/replay mode; demo works without hardware.
- **Checkpoint 4:** A clean, honest result summary exists with baselines and caveats.

### Integration rule

All streams may work in parallel, with **one lightweight coordination message** at each checkpoint containing: status, artifact path, exact schema deviations (if any), blocker, and fallback. Avoid merging unfinished experimental code into the demo branch. P5 owns contract acceptance; P4 owns running demo.

### If only 2 hours remain

1. P1: preprocessed real ErrP baseline and one measured validation metric.
2. P2: independent classical baseline, calibration or a second subject split; no large-model tuning.
3. P3: finished controlled stimuli and event-logging plan; pilot only if hardware already works.
4. P4: scripted agent with threshold-triggered review and honest replay UI.
5. P5: baseline comparison, screenshots and limitations; verify that the model saw real EEG.

**Kill optional features early:** live gaze, live EEG, DPO, multimodel ensembles, custom frontend polish, and indefinite hyperparameter search are all secondary to an evaluated decoder and a functioning agent loop.

---

## 10. Suggested repository layout

```text
neural-critic/
├── README.md                         # This document
├── requirements-cpu.txt
├── requirements-gpu.txt
├── configs/
│   ├── split.yaml                    # Locked subject/session split rules
│   ├── decoder.yaml                  # Channel order, preprocessing, epoch specs
│   └── policy.yaml                   # Conservative review thresholds
├── data/
│   ├── raw/                          # Gitignored; consent/licence restricted
│   ├── processed/                    # Gitignored; dataset provenance retained
│   ├── pilot/                        # Logs, raw sensors only with consent
│   └── fixtures/                     # Tiny explicitly synthetic *software* fixtures
├── eeg/                              # P1/P2
│   ├── train_cnn.py
│   ├── train_alt.py
│   ├── predict_cnn.py
│   ├── predict_alt.py
│   └── features.py
├── models/                           # Checkpoints + metadata
├── experiment/                       # P3
│   ├── stimuli.json
│   ├── run_pilot.py
│   └── README.md
├── agent/                            # P4
│   ├── step_agent.py
│   ├── policy.py
│   └── predictor_adapter.py
├── app/                              # P4
│   └── demo.py
├── eval/                             # P5
│   ├── splits.py
│   ├── metrics.py
│   ├── offline_agent_eval.py
│   └── make_report.py
├── tests/                            # P4/P5
│   ├── test_contract.py
│   ├── test_agent_policy.py
│   └── test_split_leakage.py
└── reports/
    ├── cnn_metrics.json
    ├── alt_metrics.json
    ├── summary.md
    └── figures/
```

### Setup

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -U pip
python -m pip install numpy scipy pandas scikit-learn matplotlib mne moabb braindecode torch pytest pyyaml
```

Use each developer's own Python environment and GPU device. The exact PyTorch CUDA installation should match the user's local driver and the official PyTorch selector. Avoid transferring multi-gigabyte datasets through Git; keep hashes and acquisition instructions instead. Pin actual working dependency versions before final submission.

### Practical first commands after code exists

```bash
pytest -q
python eeg/train_cnn.py --config configs/decoder.yaml
python eeg/train_alt.py --config configs/decoder.yaml
python app/demo.py --predictor mock
python eval/make_report.py
```

These are **target command contracts** to implement, not runnable scripts included in this README. The project can use Streamlit, Gradio or a minimal local web interface; choose whichever P4 can ship fastest.

---

## 11. Demo narrative (90–120 seconds)

1. **Problem:** Traditional agents miss errors and subjective failures; explicit feedback is slow.
2. **Neurotech input:** Show real EEG event-locked windows and one held-out decoder result, including uncertainty.
3. **Agent example:** Display a deliberately confusing or subtly wrong step from a fixed prompt.
4. **Feedback:** Show a model score from genuine held-out data or on-task live recording; the UI explicitly marks *replay* versus *live*.
5. **Intervention:** If high score, the agent reviews or rewrites the step.
6. **Evaluation:** Show baseline vs neural decoder, false-positive rate, and what was/wasn't shown to improve.
7. **Future:** Expand from perceived error to subjective interpretability and validated preference learning.

**Backup demo:** Scripted agent + held-out public EEG replay with precomputed real predictions. No hardware or external LLM API needed at presentation time. Make replay provenance visible.

---

## 12. Acceptance checklist for the final submission

### AI / neuroscience

- [ ] Actual trained or meaningfully adapted model using **real** EEG or physiological data.
- [ ] Dataset details, labels, event definitions, licence and provenance recorded.
- [ ] Held-out split that avoids trial/subject leakage, with at least one honest metric and baseline.
- [ ] Model checkpoints or reproducible scripts, and preprocessing consistency.
- [ ] Claims distinguish perceived error from objective correctness.

### Engineering

- [ ] Agent checkpoints and review/continue actions function.
- [ ] Deterministic mock mode and documented real/replay mode.
- [ ] JSON inference contract and timestamped event log validated.
- [ ] Graceful abstention when EEG confidence/quality is poor.
- [ ] No raw personal recordings exposed to third-party AI APIs without explicit consent.

### Research quality

- [ ] Real EEG vs mock/demo data clearly labelled.
- [ ] Baseline vs neural results shown on identical held-out data.
- [ ] False alarms and latency reported, not just accuracy.
- [ ] Caveats about task transfer, subjective interpretation, tiny sample size and artefacts.
- [ ] If claiming better outputs, include objective and human-rating comparisons with matched revision budgets.

### Safety & ethics

- [ ] Voluntary, informed sensor participation; no covert recording.
- [ ] No diagnosis, protected-trait inference or medical claims from hackathon participants.
- [ ] Store minimal pseudonymous data and provide deletion options.
- [ ] Agent's actions are observable and reversible; human override available.
- [ ] External dataset licences respected; don't redistribute restricted derivatives without permission.

---

## 13. Stretch research questions after the MVP

1. **Two-head decoder:** Can EEG distinguish *noticing an error* from *finding an explanation unintuitive* when correctness is held fixed?
2. **Gaze-conditioned neural interpretation:** Does conditioning EEG on which line was fixated improve attribution to a specific bad step?
3. **Uncertainty-aware human-in-the-loop policy:** Can we optimise review thresholds under a fixed budget of false interruptions?
4. **Self-supervised pretraining:** Does masked-channel or masked-time pretraining on unlabelled EEG improve low-data task transfer?
5. **Cross-participant calibration:** How many labelled events are needed to adapt the decoder to a new user?
6. **Pairwise preference validation:** Do EEG-derived preference rankings agree with later explicit comparisons on unseen prompts?
7. **Causal interpretability:** Which learned EEG features drive alerts, and are they dominated by blinks, stimulus surprise, or neural error processing?
8. **Adaptive agent experiment:** Does neural feedback help above random feedback with equal review count and equal extra LLM tokens?

---

## 14. One-paragraph pitch

**Neural Critic** explores whether an AI assistant can learn from the reactions humans have *before they can articulate feedback*. Using EEG, we train a model to recognise neural responses associated with observed mistakes, and connect its predictions to a stepwise AI agent that can pause and reconsider questionable code, mathematics or explanations. Our short-term goal is an evaluated EEG decoder and transparent intervention prototype; our longer-term ambition is to turn validated implicit reactions into preference signals for improving AI outputs on qualities like clarity and intuitiveness that conventional automated metrics struggle to measure. Unlike a generic “mind-reading” claim, the project carefully separates measured neural error responses, human-perceived problems, and objectively verified output quality.

---

## References and acknowledgments

- Chavarriaga, R., & Millán, J. D. R. (2010). *Learning from EEG Error-Related Potentials in Noninvasive Brain-Computer Interfaces*. [DOI](https://doi.org/10.1109/TNSRE.2010.2053387).
- [BNCI2015-013 dataset via MOABB](https://moabb.neurotechx.com/docs/generated/moabb.datasets.BNCI2015_013.html).
- [NEMAR BNCI2015-013 dataset](https://www.nemar.org/dataset/nm000168).
- (2019). *Online asynchronous decoding of error-related potentials during continuous robot control*. [Scientific Reports](https://www.nature.com/articles/s41598-019-54109-x).
- [MNE-Python](https://mne.tools/stable/), [Braindecode](https://braindecode.org/), [MOABB](https://moabb.neurotechx.com/), [PyTorch](https://pytorch.org/).

**Scientific transparency note:** Public ErrP data involving cursor errors is a foundation for a decoder and a benchmark. Generalisation to evaluating live LLM text is a hypothesis to be tested separately. Any hackathon result should state explicitly which hypothesis it supports.
