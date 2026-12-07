# Held-out test evaluation

Test images: 6623; melanoma cases: 116.
Always-negative accuracy: 0.9825; recall: 0.
Split manifest SHA256: 4fb3152de0acec05a028e2f5383629d0148d9a73a23c17a0509ac7348946caa8

Thresholds and checkpoints were selected using validation data.

## resnet18-long

- run: resnet18-long
- model: resnet18
- threshold: 0.8614460229873657
- roc_auc: 0.8716673820765966
- average_precision: 0.16218438046571546
- accuracy: 0.9442850671900951
- precision: 0.141643059490085
- recall: 0.43103448275862066
- specificity: 0.9534347625633933
- f1: 0.21321961620469082
- tn: 6204
- fp: 303
- fn: 66
- tp: 50

## efficientnet-b0

- run: efficientnet-b0
- model: efficientnet-b0
- threshold: 0.8437368273735046
- roc_auc: 0.8708221384927638
- average_precision: 0.13806681350868039
- accuracy: 0.9513815491469123
- precision: 0.16987179487179488
- recall: 0.45689655172413796
- specificity: 0.9601967112340556
- f1: 0.24766355140186916
- tn: 6248
- fp: 259
- fn: 63
- tp: 53

## Interpretation limits

One split and seed do not establish statistical superiority. Review exported errors and source images before drawing conclusions. Scores are uncalibrated; this is educational research, not clinical validation.

## Comparison at the baseline's validation false-positive budget

The saved ResNet18 cutoff produced 142 false positives among 3,261 validation negatives. Using only validation predictions, we picked the EfficientNet-B0 cutoff (0.792940) with the highest validation recall at or below that same false-positive budget. It produced 142 validation false positives, then flagged 59 of 116 held-out melanomas with 326 held-out false positives. ResNet18 at its saved cutoff flagged 50 of 116 with 303 false positives. Matching on validation does not guarantee equal false-positive counts on held-out images.
