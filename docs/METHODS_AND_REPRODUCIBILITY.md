# Methodology & Reproducibility Guide

This document details the experimental controls, statistical audits, and deployment architecture behind **Lesion Lab** (Columbia STAT UN3108).

## 1. Data & Leakage Prevention

- **Training / Validation / Held-Out Split:** 33,126 dermoscopic images from **SIIM-ISIC 2020** (584 melanoma, 1.76% overall prevalence) split strictly by `patient_id` into `train.csv`, `val.csv`, and `test.csv` (`results/splits/manifest.json`). No patient appears in more than one split.
- **External Validation Cohort:** 6,191 named-diagnosis dermoscopic images from **ISIC 2019** (1,327 melanoma, 21.4% prevalence), evaluated zero-shot using the exact validation-selected cutoff from SIIM-ISIC 2020 (`results/splits/isic-2019-external-evaluation/`).
- **Split Integrity:** `skin_project.pipeline.verify()` and `scripts/audit_predictions.py` verify file existence, split disjointness, and label integrity before scoring.

## 2. Models & Training Protocol

| Model | Initialization | Loss Weighting | Selection Criterion |
| :--- | :--- | :--- | :--- |
| Custom CNN (3-conv + GAP) | Random (from scratch) | Class-weighted BCE | Validation ROC-AUC / AP |
| ResNet18 | ImageNet-1K pretrained | Class-weighted BCE (ablation: `55.5 -> 7.45`) | Validation ROC-AUC / AP |
| EfficientNet-B0 | ImageNet-1K pretrained | Class-weighted BCE | Validation AP |

All inputs are RGB resized to `224x224` and normalized with ImageNet channel statistics (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).

## 3. Statistical Audits

### Patient-Clustered Bootstrap (`scripts/audit_predictions.py`)
- Resamples **412 held-out patients** (with all images belonging to a sampled patient included together) across **1,000 bootstrap replicates** (`seed=42`) to account for within-patient correlation.
- Reports 95% confidence intervals for ROC-AUC, Average Precision, Sensitivity, Specificity, and paired model differences (`ResNet18 - CNN`).

### Post-Hoc Calibration, McNemar & Subgroup Audit (`scripts/clinical_audit.py`)
- **5-Fold Patient-Clustered Platt Scaling:** Fits logistic calibration $\sigma(a \cdot \text{logit} + b)$ out-of-fold grouped strictly by `patient_id`. Reduces ResNet18 ECE from `0.3433` to `0.0018` and Brier score from `0.2388` to `0.0164` (below the prevalence-only Brier baseline `0.0172`).
- **McNemar's Continuity-Corrected Test:** Tests paired binary decision agreement at validation cutoffs (`χ² = 2275.9`, `p < 1e-300`).
- **Subgroup Audit:** Reports ROC-AUC and AP stratified by `sex`, `age_group` (`<40`, `40-59`, `60+`), and `anatomical_site`, exposing lower performance on `palms/soles` (`0.667` ROC-AUC, `n=53`, 2 positives) and `<40` (`0.032` AP, 12 positives).

## 4. Production ONNX Runtime, 4-View TTA & Grad-CAM

- `scripts/export_onnx.py` verifies the SHA-256 of `services/inference/weights/{cnn,resnet18}/model.pt` and exports self-contained single-file ONNX graphs (`model.onnx`) with dynamic batching (`[1..8, 3, 224, 224]`) and exact analytical Grad-CAM (`logit`, `cam`).
- `services/inference/main.py` runs `onnxruntime` CPU (`CPUExecutionProvider`) on Vercel, supporting:
  - **4-view TTA:** averages sigmoid probabilities across original, horizontal flip, vertical flip, and 180° rotation.
  - **Grad-CAM overlay:** normalizes the `224x224` activation map and blends it over the input image as a PNG data URL.
- `scripts/verify_onnx_parity.py` verifies `<= 1e-5` probability agreement and exact threshold decision parity against PyTorch across gallery and near-cutoff ISIC images.

## 5. Reproducing Locally

```sh
# 1. Run the full unit, service, and clinical audit test suite
PYTHONPATH=. python -m unittest discover -s tests -v

# 2. Verify website contracts and JS/Python syntax
python scripts/check_website.py
node --check website/models.js

# 3. Re-run the clinical subgroup & calibration audit
python scripts/clinical_audit.py

# 4. Re-run PyTorch vs ONNX Runtime parity (single-pass, 4-view TTA, Grad-CAM)
python scripts/verify_onnx_parity.py
```
