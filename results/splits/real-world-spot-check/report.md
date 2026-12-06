# Real-world photo spot-check

Ran local inference on all 35 real-world photos in the evaluation set. Folder labels were used as supplied: 32 melanoma and 3 non-melanoma. The updated ZIP’s evaluation preprocessing, verified local checkpoints, and their original validation thresholds were used.

This is an exploratory comparison against user-provided folder labels. It includes two screenshots and one conflicting filename. Photos may show the same case in multiple views, and some appeared in the earlier gallery spot-check. No thresholds were tuned. Keep the held-out Kaggle evaluation as the primary comparison.

| Model | Threshold | Melanoma flagged | Melanoma missed | Non-melanoma correct | False positives |
| --- | ---: | ---: | ---: | ---: | ---: |
| CNN baseline | 0.406118 | 30/32 | 2/32 | 1/3 | 2/3 |
| ResNet18, epoch 9 | 0.861446 | 16/32 | 16/32 | 3/3 | 0/3 |
| ResNet18, reduced class weight | 0.492973 | 3/32 | 29/32 | 3/3 | 0/3 |

The per-photo scores are sigmoid outputs. A flagged result means the score met the saved threshold.

| File | Folder label | CNN | ResNet18 epoch 9 | ResNet18 reduced weight | Review note |
| --- | --- | --- | --- | --- | --- |
| 12-pubic-melanoma-m.jpg | melanoma | 0.695553 (flagged) | 0.944271 (flagged) | 0.409285 (below cutoff) |  |
| About-Cancer_1-Melanoma-that-has-developed-from-a-suspicious-dark-mole-200wflipped.webp | melanoma | 0.497954 (flagged) | 0.728144 (below cutoff) | 0.291827 (below cutoff) |  |
| About-Cancer_3-Melanoma-from-a-mole-that-was-once-an-even-colour-and-shape-but-has-now-changed-200W.webp | melanoma | 0.653113 (flagged) | 0.725494 (below cutoff) | 0.231686 (below cutoff) |  |
| About-Cancer_5-Melanoma-that-has-developed-from-a-long-standing-mole-that-is-starting-to-spread-200W.webp | melanoma | 0.687365 (flagged) | 0.757807 (below cutoff) | 0.428566 (below cutoff) |  |
| About-Cancer_6-Melanoma-from-a-new-odd-looking-growing-lesion-on-the-skin.webp | melanoma | 0.510014 (flagged) | 0.887775 (flagged) | 0.491492 (below cutoff) |  |
| About-cancer_4-Melanoma-from-a-mole-with-changing-shape-and-colour-200W.webp | melanoma | 0.631438 (flagged) | 0.843456 (below cutoff) | 0.385293 (below cutoff) |  |
| Screenshot 2026-12-05 at 21.53.01.png | melanoma | 0.420193 (flagged) | 0.937548 (flagged) | 0.442926 (below cutoff) | Screenshot |
| acral-lentiginous-melanoma-3.jpg | melanoma | 0.723391 (flagged) | 0.888585 (flagged) | 0.454807 (below cutoff) |  |
| aem-thumbnail-1280-1280-1.jpg | melanoma | 0.671667 (flagged) | 0.752514 (below cutoff) | 0.300554 (below cutoff) |  |
| aem-thumbnail-1280-1280-2.jpg | melanoma | 0.653803 (flagged) | 0.893975 (flagged) | 0.420311 (below cutoff) |  |
| aem-thumbnail-1280-1280-3.jpg | melanoma | 0.531516 (flagged) | 0.783005 (below cutoff) | 0.447925 (below cutoff) |  |
| aem-thumbnail-1280-1280.jpg | melanoma | 0.689872 (flagged) | 0.914616 (flagged) | 0.406058 (below cutoff) |  |
| cancer-melanoma-10-restricted.png | melanoma | 0.847201 (flagged) | 0.766606 (below cutoff) | 0.236498 (below cutoff) |  |
| cq5dam.web.1280.1280-1.jpg | melanoma | 0.499834 (flagged) | 0.784486 (below cutoff) | 0.337333 (below cutoff) |  |
| cq5dam.web.1280.1280-2.jpg | melanoma | 0.533964 (flagged) | 0.677984 (below cutoff) | 0.316978 (below cutoff) |  |
| cq5dam.web.1280.1280-3.jpg | melanoma | 0.650078 (flagged) | 0.901548 (flagged) | 0.404548 (below cutoff) |  |
| cq5dam.web.1280.1280-4.jpg | melanoma | 0.801700 (flagged) | 0.720892 (below cutoff) | 0.206514 (below cutoff) |  |
| cq5dam.web.1280.1280-5.jpg | melanoma | 0.742196 (flagged) | 0.810965 (below cutoff) | 0.350410 (below cutoff) |  |
| cq5dam.web.1280.1280-6.jpg | melanoma | 0.634543 (flagged) | 0.828470 (below cutoff) | 0.310683 (below cutoff) |  |
| cq5dam.web.1280.1280.jpg | melanoma | 0.680744 (flagged) | 0.788870 (below cutoff) | 0.256348 (below cutoff) |  |
| lm3.jpg | melanoma | 0.619568 (flagged) | 0.969231 (flagged) | 0.556524 (flagged) |  |
| melanoma-143.jpg | melanoma | 0.498173 (flagged) | 0.958357 (flagged) | 0.445923 (below cutoff) |  |
| nodular-melanoma-0001.jpg | melanoma | 0.446582 (flagged) | 0.878329 (flagged) | 0.394469 (below cutoff) |  |
| ssm16-1-1.jpg | melanoma | 0.550411 (flagged) | 0.664061 (below cutoff) | 0.396913 (below cutoff) |  |
| ssm26.jpg | melanoma | 0.509829 (flagged) | 0.973106 (flagged) | 0.515624 (flagged) |  |
| ssm41.jpg | melanoma | 0.501415 (flagged) | 0.942868 (flagged) | 0.464921 (below cutoff) |  |
| superficial-spreading-melanoma-0006.jpg | melanoma | 0.303400 (below cutoff) | 0.881025 (flagged) | 0.364871 (below cutoff) |  |
| superficial-spreading-melanoma-0008.jpg | melanoma | 0.603924 (flagged) | 0.531858 (below cutoff) | 0.293730 (below cutoff) |  |
| superficial-spreading-melanoma-0009.jpg | melanoma | 0.345558 (below cutoff) | 0.896064 (flagged) | 0.453545 (below cutoff) |  |
| superficial-spreading-melanoma-0018.jpg | melanoma | 0.565776 (flagged) | 0.600578 (below cutoff) | 0.363269 (below cutoff) |  |
| superficial-spreading-melanoma-0019.jpg | melanoma | 0.628813 (flagged) | 0.995041 (flagged) | 0.515477 (flagged) |  |
| umj0083-0103-f1.jpg | melanoma | 0.468275 (flagged) | 0.977202 (flagged) | 0.443687 (below cutoff) |  |
| About-Cancer_2-Suspicious-irritated-mole-found-not-to-be-melanoma-200W.webp | not melanoma | 0.431787 (flagged) | 0.546798 (below cutoff) | 0.372642 (below cutoff) |  |
| Screenshot 2026-12-05 at 21.52.54.png | not melanoma | 0.340411 (below cutoff) | 0.728948 (below cutoff) | 0.362711 (below cutoff) | Screenshot |
| amelanotic-melanoma-2m.jpg | not melanoma | 0.572755 (flagged) | 0.744921 (below cutoff) | 0.337207 (below cutoff) | Filename conflicts with the folder label |
