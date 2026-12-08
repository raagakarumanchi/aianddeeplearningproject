# Post-hoc calibration & uncertainty report (weighted-seed-ensemble)

All calibrators were fitted strictly on the frozen SIIM–ISIC 2020 validation split and evaluated on the untouched held-out test set.

## Held-out calibration transfer

| Method | ROC-AUC | Avg Precision | Brier ↓ | Brier Skill ↑ | Log-loss ↓ | ECE ↓ | Adaptive ECE ↓ | Mean score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| raw | 0.8739 | 0.1420 | 0.1933 | -10.2345 | 0.5345 | 0.3136 | 0.3136 | 0.3311 |
| logit_prior_shift | 0.8739 | 0.1420 | 0.0161 | +0.0656 | 0.0696 | 0.0017 | 0.0024 | 0.0180 |
| platt | 0.8739 | 0.1420 | 0.0161 | +0.0641 | 0.0696 | 0.0013 | 0.0016 | 0.0180 |
| isotonic | 0.8699 | 0.1151 | 0.0161 | +0.0655 | 0.0812 | 0.0007 | 0.0013 | 0.0176 |

### Paired patient-bootstrap 95% intervals (calibrated minus raw)

- **logit_prior_shift**: Brier Δ `[-0.1986, -0.1567]`, ECE Δ `[-0.3420, -0.2812]`
- **platt**: Brier Δ `[-0.1986, -0.1567]`, ECE Δ `[-0.3421, -0.2814]`
- **isotonic**: Brier Δ `[-0.1986, -0.1569]`, ECE Δ `[-0.3433, -0.2814]`

## Ensemble epistemic uncertainty & selective deferral

Error-detection AUROC — epistemic seed std: **0.593**, predictive entropy: **0.650**. Spearman ρ(epistemic std, entropy) = **0.742**.

| Signal | Coverage | Retained FP | Retained FN | Deferred melanomas | Deferred FP | Retained ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| epistemic_std | 100% | 1560 | 19 | 0 | 0 | 0.8739 |
| epistemic_std | 95% | 1537 | 17 | 3 | 23 | 0.8770 |
| epistemic_std | 90% | 1506 | 16 | 7 | 54 | 0.8794 |
| epistemic_std | 85% | 1441 | 15 | 14 | 119 | 0.8806 |
| epistemic_std | 80% | 1352 | 14 | 19 | 208 | 0.8841 |
| epistemic_std | 70% | 1108 | 11 | 30 | 452 | 0.8976 |
| predictive_entropy | 100% | 1560 | 19 | 0 | 0 | 0.8739 |
| predictive_entropy | 95% | 1560 | 17 | 2 | 0 | 0.8748 |
| predictive_entropy | 90% | 1560 | 14 | 5 | 0 | 0.8770 |
| predictive_entropy | 85% | 1560 | 9 | 10 | 0 | 0.8825 |
| predictive_entropy | 80% | 1485 | 6 | 16 | 75 | 0.8897 |
| predictive_entropy | 70% | 1092 | 6 | 25 | 468 | 0.8997 |

![Calibration reliability and selective deferral](calibration_reliability.png)
