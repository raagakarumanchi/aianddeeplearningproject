# Post-hoc calibration & uncertainty report (seed-ensemble)

All calibrators were fitted strictly on the frozen SIIM–ISIC 2020 validation split and evaluated on the untouched held-out test set.

## Held-out calibration transfer

| Method | ROC-AUC | Avg Precision | Brier ↓ | Brier Skill ↑ | Log-loss ↓ | ECE ↓ | Adaptive ECE ↓ | Mean score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| raw | 0.8738 | 0.1416 | 0.1934 | -10.2407 | 0.5349 | 0.3134 | 0.3134 | 0.3309 |
| logit_prior_shift | 0.8738 | 0.1416 | 0.0161 | +0.0664 | 0.0696 | 0.0014 | 0.0033 | 0.0178 |
| platt | 0.8738 | 0.1416 | 0.0161 | +0.0649 | 0.0696 | 0.0011 | 0.0024 | 0.0179 |
| isotonic | 0.8679 | 0.1162 | 0.0160 | +0.0689 | 0.0844 | 0.0008 | 0.0028 | 0.0174 |

### Paired patient-bootstrap 95% intervals (calibrated minus raw)

- **logit_prior_shift**: Brier Δ `[-0.1990, -0.1567]`, ECE Δ `[-0.3420, -0.2813]`
- **platt**: Brier Δ `[-0.1989, -0.1567]`, ECE Δ `[-0.3423, -0.2811]`
- **isotonic**: Brier Δ `[-0.1988, -0.1567]`, ECE Δ `[-0.3432, -0.2813]`

## Ensemble epistemic uncertainty & selective deferral

Error-detection AUROC — epistemic seed std: **0.479**, predictive entropy: **0.466**. Spearman ρ(epistemic std, entropy) = **0.738**.

| Signal | Coverage | Retained FP | Retained FN | Deferred melanomas | Deferred FP | Retained ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| epistemic_std | 100% | 263 | 68 | 0 | 0 | 0.8738 |
| epistemic_std | 95% | 263 | 65 | 3 | 0 | 0.8773 |
| epistemic_std | 90% | 263 | 61 | 7 | 0 | 0.8799 |
| epistemic_std | 85% | 262 | 54 | 14 | 1 | 0.8807 |
| epistemic_std | 80% | 257 | 50 | 19 | 6 | 0.8841 |
| epistemic_std | 70% | 245 | 42 | 30 | 18 | 0.8977 |
| predictive_entropy | 100% | 263 | 68 | 0 | 0 | 0.8738 |
| predictive_entropy | 95% | 263 | 65 | 3 | 0 | 0.8766 |
| predictive_entropy | 90% | 263 | 63 | 5 | 0 | 0.8766 |
| predictive_entropy | 85% | 263 | 59 | 9 | 0 | 0.8802 |
| predictive_entropy | 80% | 263 | 51 | 17 | 0 | 0.8913 |
| predictive_entropy | 70% | 263 | 43 | 25 | 0 | 0.9000 |

![Calibration reliability and selective deferral](calibration_reliability.png)
