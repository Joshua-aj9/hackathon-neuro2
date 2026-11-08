# P1 experimental architecture/preprocessing search

> **Train/validation only. No test data was loaded, scored, or reported.** Subject 01 was excluded from all data loading.

## Split and protocol

Training subjects: [2, 3, 5, 6]; validation subject: 4; excluded outer test subject: 1.
Training events: 4341; validation events: 1052. Train class counts (correct/error): [3465, 876]; validation class counts (correct/error): [841, 211]. The shared seed-42 first LOSO fold supplied this split. Preprocessing and per-channel standardisation were fit/applied without using validation labels for the training transform. Validation labels were used for early stopping, XGBoost boosting-round selection, and the separately reported validation-selected threshold.

Positive class is raw event codes 6/9 (error=1); correct is 0. Threshold 0.5 uses the uncalibrated sigmoid/score probability. Validation-selected thresholds maximize balanced accuracy on the validation subject and are therefore tuning results, not independent performance estimates.
Environment: {"device": "cuda", "numpy": "1.26.4", "python": "3.12.4", "scikit_learn": "1.5.2", "torch": "2.4.0+cu124", "xgboost": "3.0.5", "xgboost_device": "cpu (n_jobs=4)", "xgboost_tree_method": "hist"}.

## Preprocessing variants (same EEGNet baseline)

| config | filter | sample rate | window | CAR | train AUROC | val AUROC | val PR-AUC | Nyquist attenuation | val BA @0.5 | val BA @selected threshold | best epoch | runtime s |
|---|---:|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline_1_10hz_64hz_600ms_car | 1–10 Hz | 64 Hz | 0–0.6 s | yes | 0.817 | 0.705 | 0.399 | -44.1 dB | 0.644 | 0.655 | 3 | 2.6 |
| band_1_8hz | 1–8 Hz | 64 Hz | 0–0.6 s | yes | 0.812 | 0.696 | 0.391 | -53.0 dB | 0.639 | 0.654 | 3 | 2.4 |
| band_1_12hz | 1–12 Hz | 64 Hz | 0–0.6 s | yes | 0.818 | 0.715 | 0.407 | -37.1 dB | 0.648 | 0.660 | 3 | 2.4 |
| sample_128hz | 1–10 Hz | 128 Hz | 0–0.6 s | yes | 0.830 | 0.715 | 0.416 | -69.9 dB | 0.648 | 0.667 | 3 | 3.9 |
| window_400ms | 1–10 Hz | 64 Hz | 0–0.4 s | yes | 0.736 | 0.611 | 0.279 | -44.1 dB | 0.584 | 0.598 | 3 | 2.1 |
| no_common_average_reference | 1–10 Hz | 64 Hz | 0–0.6 s | no | 0.723 | 0.623 | 0.340 | -44.1 dB | 0.586 | 0.608 | 1 | 2.1 |

## EEGNet architecture and optimizer variants (baseline preprocessing)

| config | parameters | train AUROC | val AUROC | val PR-AUC | val BA @0.5 | val BA @selected threshold | best epoch | epochs run | runtime s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| wider_filters | F1=16, D=2, F2=32, k=7, drop=0.5, lr=0.001, wd=0.01, noise=0.05, batch=128 | 0.809 | 0.644 | 0.331 | 0.591 | 0.618 | 2 | 14 | 3.1 |
| shorter_temporal_kernel | F1=8, D=2, F2=16, k=5, drop=0.35, lr=0.001, wd=0.01, noise=0.05, batch=128 | 0.794 | 0.672 | 0.366 | 0.638 | 0.644 | 2 | 14 | 2.0 |
| longer_temporal_kernel | F1=8, D=2, F2=16, k=11, drop=0.35, lr=0.001, wd=0.01, noise=0.05, batch=128 | 0.798 | 0.695 | 0.356 | 0.637 | 0.649 | 3 | 15 | 2.1 |
| smaller_lr_more_regularization | F1=8, D=2, F2=16, k=7, drop=0.5, lr=0.0003, wd=0.02, noise=0.1, batch=64 | 0.828 | 0.714 | 0.437 | 0.658 | 0.666 | 9 | 21 | 4.3 |

## Classical and XGBoost comparisons (baseline preprocessing)

| model | parameters | train AUROC | val AUROC | val PR-AUC | val BA @0.5 | val BA @selected threshold | best iteration | runtime s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| shrinkage_lda_reference | `{"features": "flattened epochs", "shrinkage": "auto", "solver": "lsqr"}` | 0.952 | 0.711 | 0.396 | 0.564 | 0.678 | — | — |
| xgb_depth2 | `{"colsample_bytree": 0.5, "early_stopping_rounds": 20, "learning_rate": 0.05, "max_depth": 2, "min_child_weight": 5, "n_estimators": 500, "reg_lambda": 5, "subsample": 0.8}` | 0.964 | 0.729 | 0.411 | 0.595 | 0.677 | 356 | 21.1 |
| xgb_depth4 | `{"colsample_bytree": 0.5, "early_stopping_rounds": 20, "learning_rate": 0.05, "max_depth": 4, "min_child_weight": 5, "n_estimators": 500, "reg_lambda": 10, "subsample": 0.8}` | 0.991 | 0.726 | 0.417 | 0.575 | 0.679 | 146 | 17.9 |
| xgb_depth3_low_lr | `{"colsample_bytree": 0.8, "early_stopping_rounds": 25, "learning_rate": 0.03, "max_depth": 3, "min_child_weight": 10, "n_estimators": 700, "reg_lambda": 10, "subsample": 0.8}` | 0.988 | 0.732 | 0.427 | 0.588 | 0.685 | 424 | 32.8 |

## Confusion counts for every configuration

Each cell is **TN / FP / FN / TP** (correct=negative; error=positive). The selected-threshold column uses a threshold chosen on validation labels.

| case | train @0.5 | validation @0.5 | validation @selected threshold |
|---|---:|---:|---:|
| baseline_1_10hz_64hz_600ms_car | 2344 / 1121 / 170 / 706 | 685 / 156 / 111 / 100 | 616 / 225 / 89 / 122 |
| band_1_8hz | 2350 / 1115 / 187 / 689 | 693 / 148 / 115 / 96 | 590 / 251 / 83 / 128 |
| band_1_12hz | 2327 / 1138 / 162 / 714 | 676 / 165 / 107 / 104 | 659 / 182 / 98 / 113 |
| sample_128hz | 2423 / 1042 / 179 / 697 | 679 / 162 / 108 / 103 | 536 / 305 / 64 / 147 |
| window_400ms | 2128 / 1337 / 247 / 629 | 623 / 218 / 121 / 90 | 563 / 278 / 100 / 111 |
| no_common_average_reference | 2018 / 1447 / 225 / 651 | 515 / 326 / 93 / 118 | 608 / 233 / 107 / 104 |
| wider_filters | 2233 / 1232 / 180 / 696 | 656 / 185 / 126 / 85 | 494 / 347 / 74 / 137 |
| shorter_temporal_kernel | 2203 / 1262 / 190 / 686 | 635 / 206 / 101 / 110 | 629 / 212 / 97 / 114 |
| longer_temporal_kernel | 2318 / 1147 / 195 / 681 | 657 / 184 / 107 / 104 | 462 / 379 / 53 / 158 |
| smaller_lr_more_regularization | 2427 / 1038 / 171 / 705 | 697 / 144 / 108 / 103 | 678 / 163 / 100 / 111 |
| shrinkage_lda_reference | 3384 / 81 / 236 / 640 | 821 / 20 / 179 / 32 | 615 / 226 / 79 / 132 |
| xgb_depth2 | 3135 / 330 / 85 / 791 | 793 / 48 / 159 / 52 | 665 / 176 / 92 / 119 |
| xgb_depth4 | 3311 / 154 / 39 / 837 | 800 / 41 / 169 / 42 | 540 / 301 / 60 / 151 |
| xgb_depth3_low_lr | 3282 / 183 / 42 / 834 | 802 / 39 / 164 / 47 | 634 / 207 / 81 / 130 |

## Multi-seed channel ZCA whitening

Seeds: [11, 23, 42, 73, 101]. Same train/validation-only split as above; the excluded test subject was not loaded. The baseline uses the existing train-fitted per-channel standardiser. The ZCA condition fits a channel mean and covariance inverse-square-root on training epochs only, transforms train and validation, then applies the model's same train-fitted per-channel standardiser.

Whitening diagnostics on training inputs: mean absolute off-diagonal channel correlation 0.4713 before vs 0.0159 after ZCA; maximum absolute deviation of whitened channel standard deviations from 1 is 0.007846.

| input transform | train AUROC mean±SD | val AUROC mean±SD | val PR-AUC mean±SD | val BA @0.5 mean±SD | val BA @selected threshold mean±SD | best epoch range |
|---|---:|---:|---:|---:|---:|---:|
| baseline_standardisation | 0.813±0.022 | 0.688±0.019 | 0.379±0.029 | 0.627±0.012 | 0.654±0.015 | 2–4 |
| channel_zca_then_standardisation | 0.763±0.069 | 0.606±0.043 | 0.282±0.042 | 0.580±0.026 | 0.591±0.028 | 1–4 |

Paired seed-to-seed validation AUROC difference (ZCA minus baseline): mean -0.082, SD 0.035, range [-0.132, -0.039]. This summarizes training-seed variation on the same validation participant; it is not a significance test or an independent sample of participants. ZCA lowered validation AUROC in all five seed-paired runs, so it did not improve this validation result despite decorrelating the training channels.

### Per-seed confusion counts

Counts are TN / FP / FN / TP; positive means error. Selected thresholds were chosen on validation labels.

| transform | seed | train @0.5 | validation @0.5 | validation @selected threshold |
|---|---:|---:|---:|---:|
| baseline_standardisation | 11 | 2312 / 1153 / 166 / 710 | 655 / 186 / 107 / 104 | 512 / 329 / 56 / 155 |
| baseline_standardisation | 23 | 2516 / 949 / 183 / 693 | 746 / 95 / 137 / 74 | 614 / 227 / 91 / 120 |
| baseline_standardisation | 42 | 2344 / 1121 / 169 / 707 | 685 / 156 / 111 / 100 | 616 / 225 / 89 / 122 |
| baseline_standardisation | 73 | 2177 / 1288 / 211 / 665 | 632 / 209 / 112 / 99 | 514 / 327 / 75 / 136 |
| baseline_standardisation | 101 | 2368 / 1097 / 176 / 700 | 693 / 148 / 120 / 91 | 569 / 272 / 73 / 138 |
| channel_zca_then_standardisation | 11 | 2322 / 1143 / 175 / 701 | 576 / 265 / 94 / 117 | 549 / 292 / 82 / 129 |
| channel_zca_then_standardisation | 23 | 2453 / 1012 / 248 / 628 | 646 / 195 / 139 / 72 | 612 / 229 / 124 / 87 |
| channel_zca_then_standardisation | 42 | 2329 / 1136 / 194 / 682 | 584 / 257 / 103 / 108 | 570 / 271 / 93 / 118 |
| channel_zca_then_standardisation | 73 | 2230 / 1235 / 216 / 660 | 558 / 283 / 112 / 99 | 622 / 219 / 125 / 86 |
| channel_zca_then_standardisation | 101 | 2165 / 1300 / 380 / 496 | 551 / 290 / 114 / 97 | 559 / 282 / 114 / 97 |

These runs repeat stochastic training only; all seeds see the same fixed validation subject. They do not establish generalisation to other subjects. No test data/results were accessed.


## Findings and limits

Best preprocessing variant was **sample_128hz** at validation AUROC 0.715 versus 0.705 for the current setup. Best additional EEGNet setting was **smaller_lr_more_regularization** at 0.714. Best XGBoost setting, **xgb_depth3_low_lr**, reached validation AUROC 0.732 but training AUROC was 0.988, a large generalisation gap.

Highest validation AUROC in this search: **xgb_depth3_low_lr** (0.732; XGBoost). This is a single validation participant and many configurations were compared, so the winner is exploratory and likely optimistic. Training/validation gaps are shown to help flag overfitting; no test score was inspected or used for this choice.

The models are compared on observed cursor-error EEG only. Results do not establish transfer to code/math or objective AI-error detection. Full histories and exact parameters are in `results.json`.
