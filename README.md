# Skin Cancer Detection Using Deep Learning

Group project for STAT UN3108: Applied Deep Learning and AI at Columbia University. This repository investigates convolutional neural networks and transfer learning for skin lesion classification on the SIIM–ISIC Melanoma Classification 2020 dataset.

The objective is to develop and evaluate models that distinguish benign from malignant lesions, then compare them on one shared, untouched test set. This is educational research. It is not a clinically validated diagnostic tool.

The competition target is melanoma, not every form of skin cancer. In `data/train.csv` that label is binary: `0` non-melanoma, `1` melanoma.

## Research questions

1. How do CNN architectures affect skin lesion classification performance?
2. Does transfer learning improve classification performance compared with training a CNN from scratch?
3. How does class imbalance affect performance, particularly malignant lesion detection?
4. How do different training strategies influence generalization?

The runnable comparison is a custom CNN trained from scratch and an ImageNet-pretrained ResNet18 with all layers fine-tuned. The project plan also named ResNet50. That model is not implemented in this repository.

## Agreed setup

Before training, the target, framework, image size, split, and evaluation measures are fixed:

- Framework: PyTorch.
- Input: 224×224 RGB, ImageNet normalization for both models. Training augmentation is horizontal and vertical flips and ±15° rotation.
- Split: one seeded, stratified, patient-group split, about 70% train / 10% validation / 20% test by images. Every patient is in only one partition. Both models use the saved files in `results/splits`. Counts and hashes are in `results/splits/manifest.json`.
- Selection metric: validation ROC-AUC. Validation F1 chooses each model's threshold.
- Final comparison: both models on the untouched test set, including a review of exported errors. Do not choose among many runs using the test set.

Class weight is computed only from training labels. Training uses binary cross-entropy, optional class weights, AdamW, weight decay, dropout in the CNN, and early stopping. The same seed and epoch budget are used for both architectures. This is one fixed recipe, not a claim that the settings are globally optimal.

## Dataset

The SIIM–ISIC 2020 metadata includes patient identifiers, age, sex, anatomical site, and the classification label. Metadata is in `data/train.csv`. Images are not in Git.

Download the competition JPEGs after accepting the Kaggle access terms: https://www.kaggle.com/competitions/siim-isic-melanoma-classification/data

Place images at `data/jpeg/train/<image_name>.jpg`. Missing images stop the run. They are never dropped silently. Pretrained ResNet weights need a network connection the first time they are downloaded. CUDA is used when it is available; otherwise training runs on CPU and is slow. Results may differ across devices.

## Data preparation

`prepare` only needs the metadata CSV. The frozen split is already in `results/splits`. Run `prepare` only if that directory is absent. Do not regenerate the split after looking at test results. Copy `manifest.json` with the experiment artifacts.

```sh
python -m skin_project.pipeline prepare
```

## Model development and experiments

Python 3.11+ is recommended. From the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
python tests/smoke_evaluation.py
python -m skin_project.pipeline train --model cnn --out results/cnn
python -m skin_project.pipeline train --model resnet18 --out results/resnet18
```

Start with those two runs. Before final evaluation, optional validation-only ablations use their own output directories: `--unweighted`, `--no-augment`, and `--lr 0.001` or `--lr 0.0001`. Keep image size, split, and epoch budget the same. Decide the tuning budget before looking at test results, and pick candidates by validation ROC-AUC.

A finished run writes best weights, validation predictions, history, and configuration. An existing output directory is not overwritten. A failed run removes its temporary files so the same destination can be retried.

## Evaluation

Compare the selected CNN run and the selected ResNet18 run only after those choices are frozen:

```sh
python -m skin_project.pipeline evaluate --runs results/cnn results/resnet18 --out results/final
```

Reported measures:

- Accuracy, precision, recall, specificity, and F1
- ROC-AUC and average precision
- Confusion counts

Malignant recall and precision matter more than accuracy because the positive class is rare. Evaluation also writes a comparison table and JSON, ROC and precision–recall curves, per-image probabilities, and ranked errors with metadata. Review false positives and false negatives in the original images. Do not treat correlations as causes.

No test performance is claimed until these commands have been run on the real images.

## Experimental results

Results will be added after training and evaluation. They will include the model comparison, training curves, confusion counts, and a qualitative error analysis. Until then, findings stay pending. `report/OUTLINE.md` is the evidence checklist and slide plan: question, dataset and split, architectures, training protocol, validation experiments, final comparison, error examples, and limitations.

## Repository

- `skin_project/pipeline.py`: split, training, and evaluation.
- `data/train.csv`: competition metadata. JPEGs belong in `data/jpeg/train/` and are not committed.
- `results/splits/`: frozen train, validation, and test metadata. Training outputs under `results/` are local and are not committed, except this split.
- `tests/`: checks for the split, training, and evaluation exports.
- `report/OUTLINE.md`: report and presentation checklist.
- `requirements.txt`: package ranges for the pipeline.

## Follow-up experiment: longer ResNet18 training

We trained an ImageNet-pretrained ResNet18 for up to 10 epochs with the same SIIM–ISIC patient splits, seed, and preprocessing as the two-epoch baseline. The best checkpoint was at epoch 9, selected by validation average precision.

| ResNet18 run | Validation average precision | Validation ROC-AUC | Recall | Precision |
| --- | ---: | ---: | ---: | ---: |
| Two-epoch baseline | 0.104 | 0.855 | 17.2% | 15.4% |
| Longer run, epoch 9 checkpoint | 0.121 | 0.858 | 37.9% | 13.4% |

Recall and precision are measured at each model's validation-selected threshold. These results use the validation split. Held-out test results in the baseline section come from the original two-epoch runs.

See the [training settings](results/resnet18-long/config.json) and [epoch history](results/resnet18-long/history.json).

To reproduce the longer run, use the saved splits and the JPEG layout documented above:

```sh
python -m skin_project.pipeline train --model resnet18 --epochs 10 --patience 5 \
  --checkpoint-metric val_average_precision --out results/rerun-resnet18-long
```

