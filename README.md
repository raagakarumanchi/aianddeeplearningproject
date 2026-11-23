# Skin Cancer Detection Using Deep Learning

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

The [split manifest](results/splits/manifest.json) records counts, seed, and checksums. Both models use the same saved splits. We checked the 425 pairs in the [official duplicate list](https://challenge.isic-archive.com/data/#2020) and found that every listed pair falls within a single split.

## Training and evaluation

- **Models:** custom CNN with random initialization and pretrained ResNet18 with all layers fine-tuned.
- **Input:** 224 × 224 RGB images with ImageNet normalization. Training uses random horizontal and vertical flips and rotation up to 15 degrees.
- **Training:** two epochs per model, batch size 32, seed 42, AdamW with learning rate of 0.0001 and weight decay of 0.0001. Binary cross-entropy uses a positive class weight computed from the training partition.
- **Selection:** validation ROC-AUC selects each saved checkpoint. Each model's classification threshold maximizes F1 on validation predictions. Final metrics use the held-out test partition.
- **Run environment:** PyTorch on Apple MPS. The completed run cached a lossless 224 × 224 PNG version of each image after RGB conversion and bilinear resizing.

## Held-out results

| Model | ROC-AUC | Average precision | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Custom CNN | 0.724 | 0.036 | 3.1% | 72.4% | 0.060 |
| Pretrained ResNet18 | 0.858 | 0.121 | 15.3% | 15.5% | 0.154 |

ResNet18 had higher ROC-AUC and average precision. At their validation-selected thresholds, the CNN detected **84 of 116** melanoma images with **2,585** false positives, and ResNet18 detected **18 of 116** with **100** false positives. The test split has a melanoma prevalence of about **1.75%**, so precision and recall are important for understanding each model's errors.

See the [full comparison](results/evaluation/comparison.csv), [ROC and precision–recall curves](results/evaluation/curves.png), and [evaluation summary](results/evaluation/report.md).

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
