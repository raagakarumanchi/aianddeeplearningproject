# Held-out test evaluation

Test images: 6623; melanoma cases: 116.
Always-negative accuracy: 0.9825; recall: 0.
Split manifest SHA256: 4fb3152de0acec05a028e2f5383629d0148d9a73a23c17a0509ac7348946caa8

Thresholds and checkpoints were selected using validation data.

## cnn

- run: cnn
- model: cnn
- threshold: 0.4061184823513031
- roc_auc: 0.7236676152472404
- average_precision: 0.03607419920751656
- accuracy: 0.6048618450853088
- precision: 0.03147246159610341
- recall: 0.7241379310344828
- specificity: 0.6027355155985862
- f1: 0.06032315978456014
- tn: 3922
- fp: 2585
- fn: 32
- tp: 84

## resnet18

- run: resnet18
- model: resnet18
- threshold: 0.9687943458557129
- roc_auc: 0.8583925533775298
- average_precision: 0.12116951458222426
- accuracy: 0.9701041823946852
- precision: 0.15254237288135594
- recall: 0.15517241379310345
- specificity: 0.9846319348394037
- f1: 0.15384615384615385
- tn: 6407
- fp: 100
- fn: 98
- tp: 18

## Interpretation limits

One split and seed do not establish statistical superiority. Review exported errors and source images before drawing conclusions. Scores are uncalibrated; this is educational research, not clinical validation.