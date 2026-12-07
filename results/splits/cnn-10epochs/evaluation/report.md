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

## cnn-10epochs

- run: cnn-10epochs
- model: cnn
- threshold: 0.59651780128479
- roc_auc: 0.7397404916720984
- average_precision: 0.03742983375291863
- accuracy: 0.8544466253963461
- precision: 0.04408602150537634
- recall: 0.35344827586206895
- specificity: 0.863377900722299
- f1: 0.07839388145315487
- tn: 5618
- fp: 889
- fn: 75
- tp: 41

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

## resnet18-reweighted

- run: resnet18-reweighted
- model: resnet18
- threshold: 0.49297335743904114
- roc_auc: 0.8390804597701149
- average_precision: 0.10272949837711402
- accuracy: 0.9740298958176054
- precision: 0.15
- recall: 0.10344827586206896
- specificity: 0.9895497156907945
- f1: 0.12244897959183673
- tn: 6439
- fp: 68
- fn: 104
- tp: 12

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

## Comparison at a common validation false-positive budget

For each checkpoint, validation data selected the cutoff with the highest melanoma recall while allowing at most 163 false positives among 3,261 validation negatives (5%). Ties used the highest cutoff. The frozen cutoffs were applied to the same 6,623 held-out images. The held-out false-positive counts can differ even under the same validation budget.

| Run | Cutoff | Validation false positives | Held-out melanomas flagged | Held-out false positives |
| --- | ---: | ---: | ---: | ---: |
| cnn | 0.664047 | 159 | 13/116 | 350 |
| cnn-10epochs | 0.648490 | 158 | 19/116 | 408 |
| resnet18 | 0.944523 | 125 | 33/116 | 227 |
| resnet18-long | 0.861446 | 142 | 50/116 | 303 |
| resnet18-reweighted | 0.435843 | 157 | 39/116 | 255 |
| efficientnet-b0 | 0.760774 | 161 | 65/116 | 365 |
