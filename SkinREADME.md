Skin Cancer Detection Using Deep Learning

1. Project Overview

This project investigates the application of convolutional neural networks (CNNs) and transfer learning to skin lesion classification using the SIIM-ISIC Melanoma Classification 2020 dataset.

The objective is to develop and evaluate deep learning models that distinguish between benign and malignant skin lesions.

This project is developed for STAT UN3108: Applied Deep Learning and AI at Columbia University.

Disclaimer: This project is intended for educational and research purposes only. It is not a clinically validated diagnostic tool.

2. Research Questions

This project investigates the following questions:

1. How do CNN architectures affect skin lesion classification performance?
2. Does transfer learning improve classification performance compared with training a CNN from scratch?
3. How does class imbalance affect model performance, particularly malignant lesion detection?
4. How do different training strategies influence model generalization?

3. Dataset

We use the SIIM-ISIC Melanoma Classification 2020 dataset.

The dataset contains dermoscopic images and associated metadata, including patient identifiers, age, sex, anatomical site, and classification labels.

The target variable is binary:

* 0: Benign
* 1: Malignant

Dataset Access

The dataset is available through the SIIM-ISIC Melanoma Classification competition on Kaggle.

Users must comply with the dataset license and applicable competition access requirements.

The complete dataset is not included in this repository because of its size.

4. Methodology

Data Preprocessing

Images are resized and normalized before training.

Data augmentation techniques are applied to training images to improve model generalization.

Patient-level data splitting is used to reduce data leakage between training, validation, and test sets.

Model Architectures

The project evaluates:

* A custom convolutional neural network
* ResNet18 with transfer learning
* ResNet50 with transfer learning

Training

Models are trained using PyTorch.

Training strategies include:

* Binary cross-entropy loss
* Class-weighted loss
* AdamW optimization
* Weight decay
* Early stopping

5. Evaluation

Model performance is evaluated using:

* Accuracy
* Precision
* Recall
* Specificity
* F1-score
* ROC-AUC
* Average precision (PR-AUC summary)
* Confusion matrices

Particular attention is given to malignant-class recall and precision because the dataset is highly imbalanced.

6. Experimental Results

Experimental results will be added after model training and evaluation.

Results will include model comparisons, training curves, confusion matrices, and qualitative error analysis.

7. Repository Structure

* code/: Jupyter notebooks, model implementations, and training scripts.
* data/: Dataset access instructions.
* results/: Experimental results, tables, and figures.
* poster/: Final presentation poster.
* report/: Final project report.
