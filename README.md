# Lesion Lab: Melanoma Classification with Deep Learning

<img src="website/logo.png" alt="Lesion Lab logo" width="96">

Group project for STAT UN3108 (Applied Deep Learning and AI) at Columbia University. We compare a custom CNN trained from scratch with an ImageNet-pretrained ResNet18 fine-tuned for binary melanoma classification using dermoscopic images from SIIM–ISIC 2020.

## Research question

How do a custom CNN and a pretrained ResNet18 compare on held-out patients for melanoma classification? We compare their ability to rank cases and their precision and recall at thresholds selected on validation data.

## Data and patient splits

The [SIIM–ISIC 2020 Challenge Dataset](https://doi.org/10.34970/2020-ds01) contains 33,126 labeled images. In [data/train.csv](data/train.csv), `target = 1` denotes melanoma and `target = 0` denotes non-melanoma. The models use image pixels as input. Patient identifiers are used to keep the saved partitions disjoint.

| Split | Images | Patients | Melanoma images |
| --- | ---: | ---: | ---: |
| Train | 23,184 | 1,436 | 410 |
| Validation | 3,319 | 208 | 58 |
| Held-out test | 6,623 | 412 | 116 |

The [split manifest](results/splits/manifest.json) records counts, seed, and checksums. Both models use the same saved, patient-disjoint partitions. Reuse these files rather than generating a new split after inspecting results.

## Training and evaluation

- **Models:** custom CNN with random initialization and pretrained ResNet18 with all layers fine-tuned.
- **Input:** 224 × 224 RGB images with ImageNet normalization. Training uses random horizontal and vertical flips and rotation up to 15 degrees.
- **Training:** two epochs per model, batch size 32, seed 42, AdamW with learning rate of 0.0001 and weight decay of 0.0001. Binary cross-entropy uses a positive class weight computed from the training partition.
- **Selection:** validation ROC-AUC selects each saved checkpoint. Each model's classification threshold maximizes F1 on validation predictions. Final metrics use the held-out test partition.
- **Run environment:** PyTorch on Apple MPS. The completed run cached a lossless 224 × 224 PNG version of each image after RGB conversion and bilinear resizing.

## Saved baseline results

| Model | ROC-AUC | Average precision | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Custom CNN | 0.724 | 0.036 | 3.1% | 72.4% | 0.060 |
| Pretrained ResNet18 | 0.858 | 0.121 | 15.3% | 15.5% | 0.154 |

The saved evaluation exports report that ResNet18 had higher ROC-AUC and average precision. At their validation-selected thresholds, the CNN detected **84 of 116** melanoma images with **2,585** false positives, and ResNet18 detected **18 of 116** with **100** false positives. The test split has a melanoma prevalence of about **1.75%**, so precision and recall are important for understanding each model's errors.

These numbers describe the existing exports; they were not regenerated during repository consolidation. See the [full comparison](results/splits/evaluation/comparison.csv), [ROC and precision–recall curves](results/splits/evaluation/curves.png), and [evaluation summary](results/splits/evaluation/report.md).

## Reproduce the comparison

1. Download and extract the **2020 training JPEGs** from the [official ISIC Challenge data page](https://challenge.isic-archive.com/data/#2020). Place them at `data/jpeg/train/<image_name>.jpg`. Use the committed `results/splits/` files.
2. From the repository root, create an environment and run the checks.

   ```sh
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   python -m unittest discover -s tests -v
   PYTHONPATH=. python tests/smoke_evaluation.py
   ```

3. Train and evaluate both models. The pipeline can resize the original JPEGs as it loads them. To use a cache of images already resized to 224 × 224 with the same preprocessing, pass `--images <cache-directory> --image-extension png` to each command. The first pretrained ResNet18 run downloads the ImageNet weights.

   ```sh
   export PYTORCH_ENABLE_MPS_FALLBACK=1
   python -m skin_project.pipeline train --model cnn --epochs 2 --out results/rerun-cnn
   python -m skin_project.pipeline train --model resnet18 --epochs 2 --out results/rerun-resnet18
   python -m skin_project.pipeline evaluate --runs results/rerun-cnn results/rerun-resnet18 --out results/rerun-evaluation
   ```

Training exports a checkpoint, configuration, history, and validation predictions for each model. Evaluation exports a comparison table, curves, training plots, and per-image results for local error analysis. Use fresh output directories for new runs. Hardware and software differences may affect reproducibility.

## Limitations

The models differ in architecture and initialization, so this comparison cannot isolate the effect of pretraining. Results reflect one patient split, one seed, and a two-epoch budget. The scores are uncalibrated and were evaluated for a course project.

## References and dataset attribution

- International Skin Imaging Collaboration. *SIIM–ISIC 2020 Challenge Dataset* (2020). [Dataset DOI](https://doi.org/10.34970/2020-ds01). The archive provides the CC BY-NC 4.0 license and contributing institutions. [Dataset and license information](https://challenge.isic-archive.com/data/#2020)
- Rotemberg et al. *A patient-centric dataset of images and metadata for identifying melanomas using clinical context.* Scientific Data 8, 34 (2021). [Dataset paper](https://doi.org/10.1038/s41597-021-00815-z)

## Longer ResNet18 experiment

The saved [configuration](results/splits/resnet18-long/config.json) and [history](results/splits/resnet18-long/history.json) describe a ten-epoch run on the same frozen split. Epoch 9 was selected by validation average precision (0.1212); its validation ROC-AUC was 0.8581. These are validation measurements, separate from the two-epoch held-out results above. The original model weights and source images are not committed.

```sh
python -m skin_project.pipeline train --model resnet18 --epochs 10 --patience 5 \
  --checkpoint-metric val_average_precision --out results/rerun-resnet18-long
```

The pipeline supports CUDA, Apple MPS, and CPU, reports training progress, and records its device, checkpoint metric, and selected epoch. The default epoch budget is two; pass an explicit budget when running comparisons. Validation ROC-AUC remains the default checkpoint metric.

## Follow-up: reduced melanoma class weight

We retrained pretrained ResNet18 on the same patient-separated splits and 224 × 224 images. We reduced the positive class weight from 55.5 to 7.45 to test whether the model could reduce false positives while preserving melanoma recall. The run stopped after six epochs and selected the epoch-1 checkpoint by validation average precision. Each run used a decision threshold selected on validation data.

| ResNet18 experiment | Test accuracy | Test average precision | Melanoma detected | False positives |
| --- | ---: | ---: | ---: | ---: |
| Two-epoch baseline | 97.0% | 0.121 | 18 of 116 | 100 |
| Longer run, epoch 9 | 94.4% | 0.162 | 50 of 116 | 303 |
| Reduced weight, epoch 1 | 97.4% | 0.103 | 12 of 116 | 68 |

The reduced-weight model had higher raw accuracy and fewer false positives, but detected fewer melanoma cases. The previous epoch-9 run had the best held-out average precision of the evaluated models and remains our recommended checkpoint for the demo.

See the [full test comparison](results/splits/reweighting-evaluation/comparison.csv), [ROC and precision–recall curves](results/splits/reweighting-evaluation/curves.png), [run settings](results/splits/reweighting-evaluation/config.json), and [epoch history](results/splits/reweighting-evaluation/history.json).

## Custom CNN follow-up: 10 epochs

We retrained the custom CNN for 10 epochs to test whether a longer training budget would improve the original two-epoch baseline. We kept the architecture, patient-separated SIIM–ISIC splits, 224 × 224 inputs, and melanoma class weight. Epoch 8 had the highest validation average precision (0.049) and was selected for evaluation.

### Held-out comparison

All six checkpoints were evaluated on the same 6,623 test images, including 116 melanomas. Each row uses the checkpoint’s own validation-selected cutoff.

| Model | Melanomas detected | False positives | Average precision | ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| Original CNN, 2 epochs | 84/116 | 2,585 | 0.036 | 0.724 |
| Retrained CNN, epoch 8 | 41/116 | 889 | 0.037 | 0.740 |
| Original ResNet18, 2 epochs | 18/116 | 100 | 0.121 | 0.858 |
| ResNet18, epoch 9 | 50/116 | 303 | **0.162** | **0.872** |
| ResNet18, reduced class weight | 12/116 | 68 | 0.103 | 0.839 |
| EfficientNet-B0, epoch 7 | 53/116 | 259 | 0.138 | 0.871 |

The retrained CNN slightly improved average precision over the original CNN. At its saved cutoff, it raised fewer false positives and detected fewer melanomas. In a separate comparison using the same 5% validation false-positive budget, the retrained CNN detected 19 of 116 held-out melanomas with 408 false positives. The original CNN detected 13 of 116 with 350 false positives.

At their saved cutoffs, EfficientNet-B0 detected more melanomas and raised fewer false positives than the retrained CNN. Epoch-9 ResNet18 had the highest held-out average precision. These results reflect one patient split and one training seed.

See the [run configuration](results/splits/cnn-10epochs/config.json), [training history](results/splits/cnn-10epochs/history.json), [training plot](results/splits/cnn-10epochs/evaluation/cnn-10epochs_training.png), [comparison table](results/splits/cnn-10epochs/evaluation/comparison.csv), [ROC and precision–recall curves](results/splits/cnn-10epochs/evaluation/curves.png), and [full evaluation report](results/splits/cnn-10epochs/evaluation/report.md).
## Planned dataset extensions

The branch notes propose adding HAM10000 as additional training data and using PAD-UFES-20 for an external test. These are plans; the current pipeline does not load either dataset.

Before implementation, obtain the datasets under their own licenses, document the binary label mapping, and check image and patient overlap against both frozen validation and test partitions. Keep external test data out of training and model selection. Report within-source and external results separately rather than treating either as clinical validation.

## Website and early prototype

- [Research website](website/README.md): static frontend and Vercel setup.
- [Independent image-training prototype](experiments/image_baseline/README.md): metadata checks, image loading, a small CNN, and transfer-learning options.
- [Report outline](report/OUTLINE.md): evidence and presentation checklist.

The prototype's synthetic optimizer check is a software test, not a skin-lesion result.
