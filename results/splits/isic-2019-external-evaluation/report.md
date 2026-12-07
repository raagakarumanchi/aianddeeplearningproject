# External ISIC 2019 binary evaluation

All 8,238 official test JPEGs matched the supplied ground-truth CSV. The primary unweighted binary evaluation uses 6,191 images: 1,327 MEL (melanoma) and 4,864 from the seven named non-melanoma diagnoses. The 2,047 UNK outlier images are reported separately. The official 2019 challenge used multiclass scoring; this report uses binary metrics and does not apply the challenge weights.

Shared image IDs: 0. Exact resized RGB matches in 2020: 0. Total excluded for overlap: 0. Exact checks cannot detect alternate views, resized or edited duplicates, or patient overlap without shared identifiers.

Each model used its frozen SIIM–ISIC 2020 validation cutoff. Images were converted to RGB, resized to 224 × 224 and normalized with the original pipeline. Checkpoint hashes were verified. No 2019 images or labels were used to fit weights or choose cutoffs in this evaluation.

| Model | 2020 cutoff | ROC-AUC | Average precision | Melanomas flagged | False positives | Specificity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CNN, 2 epochs | 0.406 | 0.657 | 0.317 | 1,296/1,327 | 4,152/4,864 | 14.6% |
| CNN, 10 epochs (epoch 8) | 0.597 | 0.591 | 0.253 | 837/1,327 | 2,534/4,864 | 47.9% |
| ResNet18, 2 epochs | 0.969 | 0.760 | 0.489 | 480/1,327 | 391/4,864 | 92.0% |
| ResNet18, epoch 9 | 0.861 | 0.705 | 0.396 | 813/1,327 | 1,702/4,864 | 65.0% |
| ResNet18, reduced class weight | 0.493 | 0.709 | 0.365 | 149/1,327 | 183/4,864 | 96.2% |
| EfficientNet-B0, epoch 7 | 0.844 | 0.725 | 0.409 | 859/1,327 | 1,485/4,864 | 69.5% |

The scored 2019 subset has 21.4% melanoma prevalence. The internal 2020 test set has 116 positives among 6,623 images (1.75%). Average precision depends on prevalence, so raw values across years require context.

The per-diagnosis file shows which 2019 categories each model flagged. UNK flags describe model behavior on outliers and are omitted from primary specificity and accuracy.

[ISIC 2019 challenge task and categories](https://challenge.isic-archive.com/landing/2019/) · [ISIC dataset and attribution](https://challenge.isic-archive.com/data/#2019)
