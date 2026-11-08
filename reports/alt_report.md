# P2 alternative decoder -- LOSO results

Dataset: BNCI2015-013 | preprocessing alt_v1 (1.0-10.0 Hz, causal, 0.0-0.6 s @ 64.0 Hz; -44.14 dB at output Nyquist)

Balanced accuracy / sensitivity / specificity shown at the fixed 0.5 threshold (as in P1's report) and at each fold's validation-selected threshold.

| model | AUROC (pooled) | per-subj AUROC | bal.acc @0.5 | sens/spec @0.5 | bal.acc @val thr | sens/spec @val thr | PR-AUC | Brier | ECE | val AUROC |
|---|---|---|---|---|---|---|---|---|---|---|
| prior | 0.500 | 0.500 ± 0.000 | 0.500 | 0.000 / 1.000 | 0.500 | 0.000 / 1.000 | 0.195 (prev 0.21) | 0.164 | 0.015 | 0.500 |
| lda | 0.752 | 0.780 ± 0.054 | 0.623 | 0.299 / 0.947 | 0.689 | 0.714 / 0.663 | 0.459 (prev 0.21) | 0.140 | 0.048 | 0.775 |
| lda_shuffled | 0.503 | 0.510 ± 0.044 | 0.500 | 0.000 / 1.000 | 0.480 | 0.554 / 0.407 | 0.207 (prev 0.21) | 0.164 | 0.011 | 0.513 |
| riemann | 0.753 | 0.770 ± 0.073 | 0.592 | 0.218 / 0.965 | 0.690 | 0.604 / 0.776 | 0.475 (prev 0.21) | 0.138 | 0.016 | 0.762 |
| tcn | 0.766 ± 0.001 (3 seeds) | 0.808 ± 0.068 | 0.645 | 0.355 / 0.936 | 0.718 | 0.690 / 0.746 | 0.491 (prev 0.21) | 0.137 | 0.053 | 0.821 |
| tcn_ens | 0.778 | 0.823 ± 0.068 | 0.674 | 0.424 / 0.925 | 0.720 | 0.703 / 0.737 | 0.512 (prev 0.21) | 0.135 | 0.060 | 0.834 |

Exported: `models/eeg_alt.pt` (tcn_ens), CPU latency batch=1: {'mean_ms': 4.899, 'p95_ms': 5.598}

- Observed-cursor ErrP decoder; says nothing about code/math reading (H2).
- 6 subjects: per-subject scores are noisy; see per_subject and seed std.
- Val-optimised threshold chosen on the calibration subject only.
