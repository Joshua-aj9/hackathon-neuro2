# P2 alternative decoder -- LOSO results

Dataset: BNCI2015-013 | preprocessing alt_v1 (1.0-10.0 Hz, causal, 0.0-0.6 s @ 64.0 Hz)

| model | AUROC (pooled) | per-subj AUROC | bal.acc @val thr | sens | spec | PR-AUC | Brier | ECE | val AUROC |
|---|---|---|---|---|---|---|---|---|---|
| prior | 0.500 | 0.500 ± 0.000 | 0.500 | 0.000 | 1.000 | 0.195 (prev 0.21) | 0.164 | 0.015 | 0.500 |
| lda | 0.752 | 0.780 ± 0.054 | 0.689 | 0.714 | 0.663 | 0.459 (prev 0.21) | 0.140 | 0.048 | 0.775 |
| lda_shuffled | 0.503 | 0.510 ± 0.044 | 0.480 | 0.554 | 0.407 | 0.207 (prev 0.21) | 0.164 | 0.011 | 0.513 |
| riemann | 0.749 | 0.774 ± 0.075 | 0.700 | 0.717 | 0.683 | 0.448 (prev 0.21) | 0.142 | 0.031 | 0.767 |
| tcn | 0.720 ± 0.007 (3 seeds) | 0.760 ± 0.046 | 0.680 | 0.656 | 0.704 | 0.406 (prev 0.21) | 0.156 | 0.076 | 0.783 |

Exported: `models/eeg_alt.pt` (tcn), CPU latency batch=1: {'mean_ms': 1.867, 'p95_ms': 2.123}

- Observed-cursor ErrP decoder; says nothing about code/math reading (H2).
- 6 subjects: per-subject scores are noisy; see per_subject and seed std.
- Val-optimised threshold chosen on the calibration subject only.
