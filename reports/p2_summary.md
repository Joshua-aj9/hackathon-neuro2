# P2 summary: alternative decoder vs P1 EEGNet

**Dataset:** BNCI2015-013, observed-cursor ErrPs. 6 subjects, 6,437 events, 20.5% errors
(raw TYP 6/9 = error, 5/10 = correct).

**Evaluation:** leave-one-subject-out with seed 42, using the same folds, events, `event_id`s
and preprocessing as P1 (`eeg/data_alt.py`: causal 1-10 Hz, CAR, 64 Hz, 0-0.6 s).
In every fold, one training-side subject is used for early stopping, Platt calibration and
the threshold.

**What this supports:** H1 only. It says nothing about reading code or maths.

## Deliverables (P2, README section 5)

| file | what |
|---|---|
| `models/eeg_alt.pt`, `models/alt_metadata.json` | exported `tcn_ens` (`eeg_alt_tcn_ens3_v2`): mean logit of 3 TCNs (seeds 42/43/44), Platt-calibrated on subject 4 |
| `eeg/predict_alt.py` | `predict_event()` contract (README 6.3) |
| `reports/alt_metrics.json`, `reports/alt_report.md` | full LOSO metrics, per subject, per seed, fold log with validation curves |
| `reports/preds_alt.jsonl` (= `preds_alt_tcn_ens.jsonl`) and `preds_alt_<model>.jsonl` | held-out LOSO predictions in the README 6.2 payload format, for P4 replay and P5 comparison |
| `reports/alt_ea/` | Run B (Euclidean alignment): not selected, kept for comparison |
| `reports/alt_v1/` | v1 run (TCN stopped on validation loss), kept for provenance |

**For P4:** replay from `reports/preds_alt.jsonl`. Do **not** run `models/eeg_alt.pt` on
BNCI2015-013 events: it was trained on every subject, so that would be leakage.

## Results on identical held-out events

Pooled AUROC and per-subject AUROC:

| model | s01 | s02 | s03 | s04 | s05 | s06 | mean | pooled |
|---|---|---|---|---|---|---|---|---|
| EEGNet (P1) | 0.869 | 0.819 | 0.790 | 0.731 | 0.854 | 0.707 | 0.795 | 0.755 |
| **tcn_ens (P2, exported)** | **0.915** | **0.830** | **0.871** | **0.748** | 0.851 | **0.720** | **0.823** | **0.778** |
| TCN v2, seed 42 (P2) | 0.892 | 0.813 | 0.870 | 0.730 | 0.833 | 0.708 | 0.808 | 0.764 |
| LDA (P2 = P1 baseline) | 0.838 | 0.824 | 0.788 | 0.703 | 0.816 | 0.712 | 0.780 | 0.752 |
| Riemann (P2) | 0.844 | 0.815 | 0.847 | 0.685 | 0.767 | 0.664 | 0.770 | 0.753 |
| tcn_ens + EA (Run B) | 0.862 | 0.789 | 0.845 | 0.732 | 0.812 | 0.650 | 0.782 | 0.741 |
| tcn_ens, 8 Unicorn channels (Run C) | 0.892 | 0.801 | 0.862 | 0.733 | 0.824 | 0.644 | 0.793 | 0.763 |
| shuffled-label LDA (control) | | | | | | | | 0.503 |

Paired subject-bootstrap of the pooled AUROC difference against EEGNet (2,000 resamples):

| model | difference | 95% CI | better on |
|---|---|---|---|
| tcn_ens | +0.023 | [+0.003, +0.048] | 5/6 subjects |
| TCN v2 single | +0.009 | [-0.014, +0.036] | 3/6 subjects |
| LDA | -0.003 | [-0.021, +0.009] | 2/6 subjects |

Confusion matrices (5,115 correct / 1,322 error):

| model, threshold | TN | FP | FN | TP | sens | spec | bal. acc |
|---|---|---|---|---|---|---|---|
| EEGNet @0.5 | 4677 | 438 | 816 | 506 | 0.383 | 0.914 | 0.649 |
| tcn_ens @0.5 | 4732 | 383 | 762 | 560 | 0.424 | 0.925 | 0.674 |
| EEGNet @ per-fold validation threshold | 3290 | 1825 | 357 | 965 | 0.730 | 0.643 | 0.687 |
| tcn_ens @ per-fold validation threshold | 3771 | 1344 | 393 | 929 | 0.703 | 0.737 | 0.720 |

## Unicorn 8-channel model (live demo only)

`models/eeg_alt_unicorn8.pt` (`eeg_alt_tcn_ens3_v2_ch8`, full reports in `reports/alt_unicorn8/`):

- **Inputs and selection:** the same recipe and rule, trained only on Fz, C3, Cz, C4, Pz,
  PO7, Oz and PO8, with CAR over those 8. Selected by validation AUROC (0.812).
- **Results:** pooled AUROC 0.763, per-subject mean 0.793. At the validation thresholds:
  TN 3774, FP 1341, FN 427, TP 895 (sensitivity 0.677, specificity 0.738, balanced accuracy 0.707).
- **Its role:** it exists so the Unicorn headset can drive the live demo
  (`p4-agent/live_eeg.py`, `eeg/unicorn_alt.py`). It does **not** replace the 64-channel
  results above.
- **Not validated:** it has not been tested on Unicorn hardware or on code/maths reading.

## How the final model was chosen

1. **v1:** the TCN early-stopped on validation BCE. Validation loss was lowest at epoch 0-2
   in most folds, so it returned near-untrained networks (pooled AUROC 0.720).
2. **v2:** early stopping on validation AUROC, lr 3e-4. This change was motivated only by
   v1's *validation* curves. Networks now train to epochs 3-41.
3. **v3 candidates, fixed before running:** a 3-seed logit ensemble, and Euclidean
   alignment (EA). Selection used mean **validation** AUROC only:
   - Run A `tcn_ens`: 0.834
   - Run A `tcn`: 0.821
   - Run B (EA) `tcn_ens`: 0.807
   - LDA: 0.775

   Run A `tcn_ens` was selected. Test results agree, but were not used for the choice.

## Caveats

- **Six subjects:** the confidence interval excludes zero, but only just. It is a coarse
  resample of 6 people.
- **Several variants tried:** P2 tried v1, v2, the ensemble and EA. Selection was
  validation-only, but each subject is a validation subject in another fold, so some
  optimism remains.
- **Unequal comparison:** EEGNet is a single seed and `tcn_ens` averages 3 seeds. A 3-seed
  EEGNet ensemble would be the fair comparison.
- **Euclidean alignment hurt** here (pooled 0.741 vs 0.778) and was not selected.
- **Subject 6 quality:** 397 of 1,102 epochs fail the training-fitted quality rule
  (amplitudes outside the training range), in both P1 and P2. The agent abstains on those.
- **Run-to-run drift:** Riemann moved 0.749 -> 0.753 between Kaggle sessions (package
  versions). LDA was identical.
- **Licence:** BNCI2015-013 is CC BY-NC-ND 4.0. Model weights and per-event predictions are
  arguably derivatives; P5 should confirm what may stay in a public repo.
