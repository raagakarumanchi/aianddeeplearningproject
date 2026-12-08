# Held-out test evaluation

Test images: 6623; melanoma cases: 116.
Always-negative accuracy: 0.9825; recall: 0.
Split manifest SHA256: 4fb3152de0acec05a028e2f5383629d0148d9a73a23c17a0509ac7348946caa8

Thresholds and checkpoints were selected using validation data.

## resnet18-short-seed-42

- run: resnet18-short-seed-42
- model: resnet18
- threshold: 0.9259089231491089
- roc_auc: 0.8585528581951533
- average_precision: 0.14113084334885756
- accuracy: 0.9723690170617545
- precision: 0.18691588785046728
- recall: 0.1724137931034483
- specificity: 0.9866297833102813
- f1: 0.17937219730941703
- tn: 6420
- fp: 87
- fn: 96
- tp: 20

## resnet18-short-seed-43

- run: resnet18-short-seed-43
- model: resnet18
- threshold: 0.8273991942405701
- roc_auc: 0.8582348982263133
- average_precision: 0.11948602659495972
- accuracy: 0.9540993507473955
- precision: 0.12992125984251968
- recall: 0.28448275862068967
- specificity: 0.9660365759950822
- f1: 0.1783783783783784
- tn: 6286
- fp: 221
- fn: 83
- tp: 33

## resnet18-short-seed-44

- run: resnet18-short-seed-44
- model: resnet18
- threshold: 0.91187983751297
- roc_auc: 0.8647318802562758
- average_precision: 0.12927308377829008
- accuracy: 0.9637626453268912
- precision: 0.15168539325842698
- recall: 0.23275862068965517
- specificity: 0.9767942216074996
- f1: 0.1836734693877551
- tn: 6356
- fp: 151
- fn: 89
- tp: 27

## seed-ensemble

- run: seed-ensemble
- model: resnet18
- threshold: 0.8304945826530457
- roc_auc: 0.873789764868603
- average_precision: 0.14158053043555904
- accuracy: 0.9500226483466707
- precision: 0.15434083601286175
- recall: 0.41379310344827586
- specificity: 0.9595819886276318
- f1: 0.22482435597189696
- tn: 6244
- fp: 263
- fn: 68
- tp: 48

## weighted-seed-ensemble

- run: weighted-seed-ensemble
- model: resnet18
- threshold: 0.6121569871902466
- roc_auc: 0.873887802525662
- average_precision: 0.14198404659192845
- accuracy: 0.7615884040465046
- precision: 0.058539529269764634
- recall: 0.8362068965517241
- specificity: 0.760258183494698
- f1: 0.10941906373378454
- tn: 4947
- fp: 1560
- fn: 19
- tp: 97

## Ensemble method

Equal-weight mean of sigmoid scores from resnet18-short-seed-42, resnet18-short-seed-43, resnet18-short-seed-44.
Its own cutoff maximizes F1 on averaged validation scores.

The weighted ensemble minimizes validation false positives on a fixed grid at the same sensitivity floor. Ties favor weights closest to equal.
Weights by run: {'resnet18-short-seed-42': 0.25, 'resnet18-short-seed-43': 0.375, 'resnet18-short-seed-44': 0.375}.

### False positives at two validation-selected cutoffs

The alternative takes the highest cutoff with validation sensitivity of at least 80.0%.
The sensitivity floor applies to validation. Held-out sensitivity can differ.

| Policy | Cutoff | Validation sensitivity | Test false positives | Test missed melanomas | Test sensitivity |
| --- | ---: | ---: | ---: | ---: | ---: |
| Validation F1 | 0.830495 | 41.4% | 263 | 68 | 41.4% |
| Validation sensitivity floor | 0.612694 | 81.0% | 1577 | 20 | 82.8% |

### Ensemble and members at the same validation sensitivity floor

| Run | Validation sensitivity | Test false positives | Test missed melanomas | Test sensitivity |
| --- | ---: | ---: | ---: | ---: |
| resnet18-short-seed-42 | 81.0% | 1792 | 18 | 84.5% |
| resnet18-short-seed-43 | 81.0% | 1902 | 18 | 84.5% |
| resnet18-short-seed-44 | 81.0% | 1685 | 23 | 80.2% |
| seed-ensemble | 81.0% | 1577 | 20 | 82.8% |
| weighted-seed-ensemble | 81.0% | 1560 | 19 | 83.6% |

## Variation across training seeds

Seeds: 42, 43, 44.
Sample standard deviations use the same held-out patients for every seed.

| Metric | Mean | Sample SD |
| --- | ---: | ---: |
| roc_auc | 0.8605 | 0.0037 |
| average_precision | 0.1300 | 0.0108 |
| recall | 0.2299 | 0.0561 |
| specificity | 0.9765 | 0.0103 |

## Interpretation limits

Results on one split do not establish statistical superiority. Review exported errors and source images before drawing conclusions. Scores are uncalibrated; this is educational research, not clinical validation.