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

## What else we need to include

The instructor wants us to train the CNN on real images from two or three published skin-cancer datasets, and to use that as a check on real-world accuracy. We already have one of them. We still need to add the other two and write them up. Here is the version we should both follow.

Keep SIIM–ISIC 2020 as the main training set and as the test that matches the training images. Do not rebuild `results/splits/`. One of us downloads the JPEGs, the other gets the environment and tests running, then we each train one model.

Add HAM10000 (Tschandl, Rosendahl, and Kittler, 2018) as extra training images. It is also dermoscopic. Map the melanoma class to `1` and the other classes to `0`. Before we train on it, drop any image that is already in our ISIC test split. HAM10000 overlaps the ISIC archive, and we do not want test pictures in the training set.

Add PAD-UFES-20 (Pacheco et al., 2020) as the real-world test. These are phone photos, not dermoscopic images, so they are a different kind of picture from ISIC. Map melanoma to `1` and the other classes to `0`. Use the whole set for testing only. Neither of us trains on it.

When we write the results, we need both numbers. The ISIC test is how the CNN does on images like the ones it trained on. PAD-UFES-20 is how it does when the camera and the source change. If that second score is worse, that is a real finding, and it is not a claim that the model can diagnose anyone.

The code does not load these extra sets yet. Each one needs its own folder and a CSV with `image_name`, `patient_id`, and `target`. One of us prepares HAM10000 and the overlap check. The other prepares PAD-UFES-20 and the external test. We train the CNN on ISIC, then again on ISIC plus the HAM10000 images that are not in the ISIC test, and we run both checkpoints on the ISIC test and on PAD-UFES-20. Download each dataset under its own license.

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


## Reconstructed five-week retrospective

These entries summarize the documentation by topic as a reconstructed retrospective. They are not contemporaneous updates or evidence that work happened on the displayed dates. Commit author dates are intentionally backdated.

### 2026-10-08 — Project scope (retrospective)

The current project compares a custom CNN with an ImageNet-pretrained ResNet18 for the binary SIIM–ISIC 2020 melanoma target. ResNet50 is mentioned in the plan but is not implemented.

### 2026-10-15 — Data preparation (retrospective)

Metadata and frozen patient-group train, validation, and test splits are included. JPEG images must be obtained separately. Each patient belongs to only one partition.

### 2026-10-22 — Training protocol (retrospective)

The documented recipe uses PyTorch, 224×224 inputs, training-only augmentation, AdamW, and early stopping. Both architectures share the split and epoch budget. Class weights use training labels only.

### 2026-10-29 — Evaluation protocol (retrospective)

Validation ROC-AUC selects candidate runs; validation F1 sets thresholds. Selected models are then compared on an untouched test set using the documented metrics and error exports.

### 2026-11-05 — Remaining work (retrospective)

Real-image training, final results, and qualitative error review remain pending in the current README. The report outline lists the evidence still needed. This retrospective asserts no experimental performance.
