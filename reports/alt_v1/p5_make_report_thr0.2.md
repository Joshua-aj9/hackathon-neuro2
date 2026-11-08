# Results summary

Dataset: BNCI2015-013 observed-cursor ErrP (PUBLIC DATASET, replay). Supports H1 only.

| model | n | bal. acc | 95% CI (by subject) | AUROC | perm. p | PR-AUC | sens | spec | Brier | ECE |
|---|---|---|---|---|---|---|---|---|---|---|
| preds_alt_lda | 6437 | 0.698 | 0.654–0.732 | 0.752 | 0.001 | 0.459 | 0.699 | 0.697 | 0.140 | 0.048 |
| preds_alt_riemann | 6437 | 0.693 | 0.644–0.742 | 0.749 | 0.001 | 0.448 | 0.725 | 0.661 | 0.142 | 0.031 |
| preds_alt_tcn | 6437 | 0.679 | 0.635–0.723 | 0.722 | 0.001 | 0.406 | 0.579 | 0.779 | 0.156 | 0.076 |
| preds_alt_lda_shuffled | 6437 | 0.505 | 0.488–0.519 | 0.503 | 0.376 | 0.207 | 0.665 | 0.346 | 0.164 | 0.011 |

Threshold 0.2. Error-class prevalence: 0.205 (needed to read PR-AUC).
