# P2 alternative decoder -- LOSO results

> **Alignment: ea** -- Euclidean alignment per subject from UNLABELLED epochs, including the test subject's (transductive: needs unlabelled calibration EEG from a new user). Labels never used.

Dataset: BNCI2015-013 | preprocessing alt_v1 (1.0-10.0 Hz, causal, 0.0-0.6 s @ 64.0 Hz; -44.14 dB at output Nyquist)

Balanced accuracy / sensitivity / specificity shown at the fixed 0.5 threshold (as in P1's report) and at each fold's validation-selected threshold.

| model | AUROC (pooled) | per-subj AUROC | bal.acc @0.5 | sens/spec @0.5 | bal.acc @val thr | sens/spec @val thr | PR-AUC | Brier | ECE | val AUROC |
|---|---|---|---|---|---|---|---|---|---|---|
| prior | 0.500 | 0.500 ± 0.000 | 0.500 | 0.000 / 1.000 | 0.500 | 0.000 / 1.000 | 0.195 (prev 0.21) | 0.164 | 0.015 | 0.500 |
| lda | 0.736 | 0.765 ± 0.054 | 0.597 | 0.222 / 0.973 | 0.673 | 0.623 / 0.723 | 0.479 (prev 0.21) | 0.139 | 0.027 | 0.762 |
| lda_shuffled | 0.501 | 0.513 ± 0.031 | 0.500 | 0.000 / 1.000 | 0.484 | 0.362 / 0.606 | 0.201 (prev 0.21) | 0.164 | 0.016 | 0.483 |
| riemann | 0.740 | 0.773 ± 0.073 | 0.597 | 0.228 / 0.967 | 0.663 | 0.668 / 0.658 | 0.480 (prev 0.21) | 0.138 | 0.042 | 0.767 |
| tcn | 0.724 ± 0.006 (3 seeds) | 0.746 ± 0.067 | 0.602 | 0.249 / 0.955 | 0.664 | 0.589 / 0.740 | 0.454 (prev 0.21) | 0.143 | 0.042 | 0.786 |
| tcn_ens | 0.741 | 0.782 ± 0.072 | 0.652 | 0.353 / 0.951 | 0.684 | 0.641 / 0.727 | 0.509 (prev 0.21) | 0.136 | 0.054 | 0.807 |

Exported: `models/eeg_alt.pt` (tcn_ens), CPU latency batch=1: {'mean_ms': 5.519, 'p95_ms': 6.493}

- Observed-cursor ErrP decoder; says nothing about code/math reading (H2).
- 6 subjects: per-subject scores are noisy; see per_subject and seed std.
- Val-optimised threshold chosen on the calibration subject only.
