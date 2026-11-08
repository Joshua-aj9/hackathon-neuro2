# P1 EEG decoder report

Dataset: BNCI2015-013; 6 subjects, 6437 event epochs; labels 0=correct (raw TYP 5/10), 1=error (raw TYP 6/9), error prevalence 0.205.

Preprocessing: causal 1–10 Hz bandpass on continuous recordings, common average reference, then decimation to 64 Hz; 64 channels in the saved channel order; 38 samples from 0 to <0.6 s. The output Nyquist is 32 Hz and the configured filter attenuates -44.14 dB there; the preprocessing guard requires at least 30 dB. Per-channel standardisation is fitted on training subjects only. The 50/60 Hz mains band is excluded by the low-pass, so no separate notch was used.

Evaluation is six-fold leave-one-subject-out (seed 42). Each fold reserves one non-test subject for early stopping, Platt calibration, and threshold selection; no test subject is used for model selection or calibration.

| decoder | AUROC | PR-AUC | balanced accuracy (0.5) | sensitivity | specificity | confusion (TN/FP/FN/TP) | mean latency (ms/event) |
|---|---:|---:|---:|---:|---:|---:|---:|
| eegnet | 0.755 | 0.444 | 0.649 | 0.383 | 0.915 | 4678/437/816/506 | 0.008 |
| shrinkage_lda | 0.752 | 0.459 | 0.623 | 0.300 | 0.947 | 4845/270/926/396 | 0.012 |
| majority | 0.475 | 0.195 | 0.500 | 0.000 | 1.000 | 5115/0/1322/0 | 0.000 |

Probabilities are calibrated on the validation subject in each fold; a second table in `cnn_metrics.json` reports results using fold-specific validation-selected thresholds. Dataset derivatives are local only under CC BY-NC-ND 4.0.

The decoder is trained on observed cursor ErrPs. The scores do not establish detection of objective errors, nor transfer to code or math reading.
