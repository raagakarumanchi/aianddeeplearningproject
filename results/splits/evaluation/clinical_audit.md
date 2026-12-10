# Clinical Subgroup, Calibration & Paired Error Audit

Evaluated on **6,623 held-out SIIM-ISIC 2020 images** (**412 patients**, **116 melanomas**, prevalence **1.75%**, prevalence-only Brier `0.0172`).

## 1. Post-Hoc Patient-Clustered Platt Calibration (5-Fold Patient CV)

| Model | Uncal Brier | Calibrated Brier | Uncal ECE | Calibrated ECE | ROC-AUC (Uncal -> Cal) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| cnn | 0.1734 | **0.0171** | 0.3710 | **0.0006** | 0.724 -> 0.718 |
| resnet18 | 0.2388 | **0.0164** | 0.3433 | **0.0018** | 0.858 -> 0.854 |

## 2. Paired McNemar's Test (ResNet18 vs. Custom CNN at Validation Cutoffs)

- ResNet18 right / CNN wrong: **2,494**
- ResNet18 wrong / CNN right: **75**
- Continuity-corrected χ² = **2275.9** (`p = 0.00e+00`)

## 3. Subgroup Performance (ResNet18 vs. Custom CNN)

| Subgroup | Images | Positives | CNN ROC-AUC | ResNet18 ROC-AUC | ResNet18 AP |
| :--- | :---: | :---: | :---: | :---: | :---: |
| sex: `female` | 3,330 | 44 | 0.765 | 0.862 | 0.079 |
| sex: `male` | 3,293 | 72 | 0.682 | 0.851 | 0.150 |
| age_group: `40-59` | 2,901 | 48 | 0.743 | 0.864 | 0.164 |
| age_group: `60+` | 1,989 | 56 | 0.714 | 0.856 | 0.156 |
| age_group: `<40` | 1,733 | 12 | 0.679 | 0.818 | 0.032 |
| anatomical_site: `head/neck` | 429 | 15 | 0.716 | 0.813 | 0.177 |
| anatomical_site: `lower extremity` | 1,664 | 22 | 0.681 | 0.922 | 0.130 |
| anatomical_site: `oral/genital` | 21 | 0 | — | — | — |
| anatomical_site: `palms/soles` | 53 | 2 | 0.500 | 0.667 | 0.091 |
| anatomical_site: `torso` | 3,373 | 50 | 0.730 | 0.861 | 0.152 |
| anatomical_site: `unknown` | 84 | 0 | — | — | — |
| anatomical_site: `upper extremity` | 999 | 27 | 0.735 | 0.833 | 0.098 |
