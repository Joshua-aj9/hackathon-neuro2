# Results summary

**PUBLIC DATASET (BNCI2015-013 observed-cursor ErrP, offline replay). Supports H1 only;** says nothing about reading code/maths or AI errors (H2/H3).

Labels: from P1's pipeline (reports/preds_cnn_with_targets.csv, raw codes 6/9 = error via eeg/data_alt.py); independent raw-code check pending.

Subject-level 95% CIs resample the 6 subjects (coarse with so few). perm. p = AUROC label-permutation test (1000 shuffles; 0.001 is the smallest possible value).

| model | events | coverage | error share | bal. acc | 95% CI | AUROC | 95% CI | perm. p | PR-AUC | sens | spec | Brier | ECE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| preds_cnn (all events) | 6437 | 100.0% | 20.5% | 0.649 | 0.573–0.713 | 0.755 | 0.694–0.827 | 0.001 | 0.444 | 0.383 | 0.914 | 0.147 | 0.067 |
| preds_cnn (quality_ok only) | 6023 | 93.6% | 20.7% | 0.651 | 0.570–0.718 | 0.766 | 0.705–0.831 | 0.001 | 0.490 | 0.369 | 0.932 | 0.139 | 0.055 |
| preds_cnn_lda_baseline (all events) | 6437 | 100.0% | 20.5% | 0.623 | 0.563–0.672 | 0.752 | 0.700–0.813 | 0.001 | 0.459 | 0.300 | 0.947 | 0.140 | 0.048 |
| preds_cnn_lda_baseline (quality_ok only) | 6023 | 93.6% | 20.7% | 0.624 | 0.561–0.674 | 0.761 | 0.708–0.815 | 0.001 | 0.504 | 0.288 | 0.960 | 0.135 | 0.039 |
| preds_alt (all events) | 6437 | 100.0% | 20.5% | 0.674 | 0.598–0.734 | 0.778 | 0.724–0.848 | 0.001 | 0.513 | 0.424 | 0.925 | 0.135 | 0.060 |
| preds_alt (quality_ok only) | 6023 | 93.6% | 20.7% | 0.679 | 0.599–0.741 | 0.787 | 0.734–0.854 | 0.001 | 0.554 | 0.419 | 0.939 | 0.128 | 0.051 |

Chance: AUROC 0.5, balanced accuracy 0.5, PR-AUC = error share. Threshold 0.5 (not tuned on test subjects).

## Per subject (all events)

| subject | n | error share | preds_cnn AUROC | preds_cnn bal. acc | preds_cnn_lda_baseline AUROC | preds_cnn_lda_baseline bal. acc | preds_alt AUROC | preds_alt bal. acc |
|---|---|---|---|---|---|---|---|---|
| s01 | 1044 | 22.5% | 0.869 | 0.732 | 0.838 | 0.695 | 0.915 | 0.795 |
| s02 | 1080 | 22.4% | 0.819 | 0.721 | 0.824 | 0.676 | 0.830 | 0.730 |
| s03 | 1036 | 18.1% | 0.790 | 0.500 | 0.788 | 0.503 | 0.871 | 0.601 |
| s04 | 1052 | 20.1% | 0.731 | 0.515 | 0.703 | 0.537 | 0.748 | 0.528 |
| s05 | 1123 | 21.5% | 0.854 | 0.718 | 0.816 | 0.667 | 0.851 | 0.709 |
| s06 | 1102 | 18.6% | 0.707 | 0.666 | 0.712 | 0.633 | 0.720 | 0.656 |

## Paired difference vs preds_cnn (all events, same subjects resampled for both)

Positive = better than the reference. If the 95% CI includes 0, the difference is within the uncertainty.

| model | ΔAUROC | 95% CI | subjects better | Δbal. acc @0.5 | 95% CI | subjects better |
|---|---|---|---|---|---|---|
| preds_cnn_lda_baseline | -0.003 | -0.021 to +0.010 | 2/6 | -0.025 | -0.042 to -0.003 | 2/6 |
| preds_alt | +0.023 | +0.003 to +0.048 | 5/6 | +0.026 | -0.002 to +0.057 | 4/6 |

## High scores: how often is a flagged event really an error? (all events)

| model | cut | events flagged | share of events | mean predicted | observed error share |
|---|---|---|---|---|---|
| preds_cnn | 0.5 | 944 | 14.7% | 0.75 | 53.6% |
| preds_cnn | 0.8 | 394 | 6.1% | 0.91 | 58.1% |
| preds_cnn_lda_baseline | 0.5 | 666 | 10.3% | 0.70 | 59.5% |
| preds_cnn_lda_baseline | 0.8 | 174 | 2.7% | 0.89 | 60.3% |
| preds_alt | 0.5 | 943 | 14.6% | 0.76 | 59.4% |
| preds_alt | 0.8 | 409 | 6.4% | 0.91 | 66.0% |

## Figures

- `reports\figures\roc.png`
- `reports\figures\per_subject_auroc.png`
- `reports\figures\calibration.png`
