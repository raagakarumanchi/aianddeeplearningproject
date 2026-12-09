# Report and presentation evidence checklist

Status: training, held-out SIIM–ISIC 2020 evaluation, patient-clustered bootstrap audit (`results/splits/evaluation/audit.json`), external ISIC 2019 evaluation (`results/splits/isic-2019-external-evaluation/report.md`), and real-world spot check (`results/splits/real-world-spot-check/report.md`) completed. Final 2-page PDF (`group_topic_2page_report.pdf`) due December 13, 2026.

1. Motivation and question: Does ImageNet transfer learning improve held-out melanoma detection over the custom CNN under the specified recipe?
2. Dataset: cite SIIM–ISIC 2020 and its license; describe patients, images, prevalence and available metadata. Explain competition label scope.
3. Protocol: include frozen manifest counts and hashes; patient disjointness; size, transforms, class weighting, optimizers, seeds and tuning budget. Discuss potential cross-patient duplicates and inspect these before locking a production experiment; patient splitting alone does not prove absence of duplicate-image leakage.
4. Models: architecture, initialization, parameter counts and computational budget. Explain full fine-tuning and baseline regularization.
5. Experiments: show validation training curves and all predeclared ablations. Record software versions, hardware, training duration and selected checkpoint.
6. Final comparison: insert untouched test results table, confusion counts, ROC and PR curves. Include always-benign baseline, test prevalence, uncertainty and limits of one split/seed. Average precision is a PR summary, not trapezoidal PR-AUC.
7. Error analysis: review source images for exported false positives/negatives. Include shared failures, representative examples and metadata breakdowns; label small-sample findings cautiously.
8. Limitations: imbalance, dataset shift, label scope, demographic representation, uncalibrated scores and no clinical validation. Weighted-loss outputs are not calibrated clinical risk probabilities.
9. Reproducibility: exact commands, manifest, and checkpoint identities.

Suggested 8-slide sequence: question; dataset and split; two architectures; training protocol; validation experiments; final comparison; error examples; limitations and next steps. Every result slide must link to a generated artifact. Until experiments finish, label results as pending rather than inserting plausible scores.
