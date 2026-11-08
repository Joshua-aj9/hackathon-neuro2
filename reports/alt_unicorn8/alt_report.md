# P2 alternative decoder -- LOSO results

> **Channel subset: 8 channels (Fz, C3, Cz, C4, Pz, PO7, Oz, PO8), CAR over these only.** A separate model for the Unicorn live demo: these numbers do not replace the 64-channel results.

Dataset: BNCI2015-013 | preprocessing alt_v1 (1.0-10.0 Hz, causal, 0.0-0.6 s @ 64.0 Hz; -44.14 dB at output Nyquist)

Balanced accuracy / sensitivity / specificity shown at the fixed 0.5 threshold (as in P1's report) and at each fold's validation-selected threshold.

| model | AUROC (pooled) | per-subj AUROC | bal.acc @0.5 | sens/spec @0.5 | bal.acc @val thr | sens/spec @val thr | PR-AUC | Brier | ECE | val AUROC |
|---|---|---|---|---|---|---|---|---|---|---|
| prior | 0.500 | 0.500 ± 0.000 | 0.500 | 0.000 / 1.000 | 0.500 | 0.000 / 1.000 | 0.195 (prev 0.21) | 0.164 | 0.015 | 0.500 |
| lda | 0.726 | 0.754 ± 0.063 | 0.611 | 0.260 / 0.963 | 0.656 | 0.617 / 0.695 | 0.467 (prev 0.21) | 0.140 | 0.033 | 0.753 |
| lda_shuffled | 0.521 | 0.497 ± 0.048 | 0.500 | 0.001 / 1.000 | 0.521 | 0.448 / 0.594 | 0.222 (prev 0.21) | 0.163 | 0.015 | 0.503 |
| riemann | 0.736 | 0.748 ± 0.069 | 0.566 | 0.163 / 0.968 | 0.680 | 0.697 / 0.664 | 0.436 (prev 0.21) | 0.143 | 0.023 | 0.737 |
| tcn | 0.751 ± 0.011 (3 seeds) | 0.784 ± 0.094 | 0.635 | 0.325 / 0.945 | 0.705 | 0.682 / 0.728 | 0.495 (prev 0.21) | 0.136 | 0.042 | 0.802 |
| tcn_ens | 0.763 | 0.793 ± 0.083 | 0.637 | 0.322 / 0.952 | 0.707 | 0.677 / 0.738 | 0.524 (prev 0.21) | 0.132 | 0.042 | 0.812 |

Exported: `models/eeg_alt.pt` (tcn_ens), CPU latency batch=1: {'mean_ms': 4.3, 'p95_ms': 4.548}

- Observed-cursor ErrP decoder; says nothing about code/math reading (H2).
- 6 subjects: per-subject scores are noisy; see per_subject and seed std.
- Val-optimised threshold chosen on the calibration subject only.
