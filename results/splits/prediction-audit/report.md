# Frozen prediction audit

The two-epoch ResNet18 ranked melanoma images above benign images more reliably than the two-epoch CNN on the frozen SIIM–ISIC 2020 test set. Both models' raw sigmoid scores showed substantial miscalibration. The analysis covers 6,623 images, including 116 melanoma images, across 412 patients.

| Checkpoint | ROC-AUC (95% interval) | Average precision (95% interval) | Brier score ↓ | ECE ↓ |
| --- | ---: | ---: | ---: | ---: |
| Custom CNN, 2 epochs | 0.724 (0.675–0.772) | 0.036 (0.027–0.062) | 0.1734 | 0.3710 |
| ResNet18, 2 epochs | 0.858 (0.821–0.892) | 0.121 (0.080–0.182) | 0.2388 | 0.3433 |

ResNet18 minus CNN was **+0.135 ROC-AUC** (95% interval +0.093 to +0.179) and **+0.085 average precision** (+0.042 to +0.140). The paired percentile intervals use 1,000 draws of whole patients with replacement and the same draw for both models. They capture test-cohort sampling variation conditional on these checkpoints and this split. Variation across training seeds, retraining, and sites remains unmeasured.

Brier score is the mean squared difference between each score and its binary label. The constant score equal to observed test prevalence (1.75%) has a Brier score of **0.0172** on this set. It serves as a descriptive reference computed from test labels. Expected calibration error (ECE) summarizes the absolute gap between mean score and observed melanoma frequency in ten equal-width bins, weighted by bin size. Brier score and ECE summarize different properties, so their rankings can differ. Both are prevalence-dependent, and ECE also depends on the binning scheme. The audit fits no calibration model.

![Reliability curves and calibration bin sizes for the two frozen baselines](reliability.png)

Each point represents a populated score bin. The right panel shows how many images support each point on a logarithmic scale.

## Frozen cutoffs and domain shift

At their original validation-selected cutoffs, the two-epoch CNN flagged 84 of 116 melanomas and 2,585 of 6,507 benign test images. ResNet18 flagged 18 of 116 melanomas and 100 of 6,507 benign images.

| Checkpoint | Sensitivity (95% interval) | Specificity (95% interval) |
| --- | ---: | ---: |
| Custom CNN, 2 epochs | 72.4% (63.8–81.0%) | 60.3% (55.5–64.5%) |
| ResNet18, 2 epochs | 15.5% (9.4–22.8%) | 98.5% (97.8–99.0%) |

These intervals use the same patient bootstrap with each original cutoff held fixed. The [machine-readable audit](audit.json) includes true and false positives, patient and image counts, and sensitivity and specificity by recorded sex and anatomical site. Some groups have very few melanoma examples. These slices are descriptive and cannot establish demographic equity. The split metadata contains no skin-tone labels.

The [existing ISIC 2019 evaluation](../isic-2019-external-evaluation/report.md) replayed those cutoffs on its named-diagnosis subset. For the two-epoch ResNet18, ROC-AUC moved from 0.858 to 0.760, and sensitivity moved from 15.5% to 36.2%. Melanoma prevalence increased from 1.75% to 21.4%, changing the baseline for average precision. Cohort composition and acquisition conditions may also differ. The overlap checks in the existing report cover exact matches and shared image IDs. Alternate views, image edits, and cross-cohort patient overlap remain possible. External calibration requires per-image 2019 scores, which are unavailable in the checked-in aggregate exports.

## Research context

Prince and Shorna's *MaxCAT-Net* bioRxiv preprint (November 2026) evaluates calibration, lesion-grouped splitting, and transfer from dermoscopic to smartphone images. That work motivates auditing score reliability alongside discrimination and replaying frozen operating points when the cohort changes. Its multiclass task and external cohort differ from Lesion Lab's binary protocol. [MaxCAT-Net, bioRxiv](https://www.biorxiv.org/content/10.64898/2026.11.01.763389v1)

Gu and colleagues' *RADIX* bioRxiv preprint (August 2026) reports separate in-distribution and independent imaging-platform tests for plant microscopy segmentation. Its benchmark design illustrates how a holdout can target a specific source of acquisition shift. For a future smartphone evaluation of Lesion Lab, group by patient where identifiers are available, check for near duplicates as well as exact matches, and define eligible diagnoses before viewing test scores. [RADIX, bioRxiv](https://www.biorxiv.org/content/10.64898/2026.08.07.743584v1)

## Reproduce

Run from the repository root with NumPy, pandas, scikit-learn, and Matplotlib installed. No image downloads, model weights, or GPU are required.

```sh
python scripts/audit_predictions.py --reliability-plot /tmp/lesion-reliability.png \
  > /tmp/lesion-lab-audit.json
```

The script hashes the frozen test split, checks prediction IDs and labels against it, then uses the scores and cutoffs in the original two-run evaluation directory. The other four checkpoints have aggregate results in the repository. Per-image results for those runs are needed to extend this audit.
