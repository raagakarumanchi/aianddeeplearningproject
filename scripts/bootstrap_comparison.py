#!/usr/bin/env python3
"""Estimate paired patient-bootstrap intervals from saved held-out predictions."""

import argparse
import csv
import math
import random
from collections import Counter
from itertools import groupby
from pathlib import Path


def read_predictions(path):
    predictions = {}
    with path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            image = row["image_name"]
            patient = row["patient_id"]
            target = int(row["target"])
            score = float(row["probability"])
            if (not image or not patient or image in predictions
                    or target not in (0, 1) or not 0 <= score <= 1):
                raise ValueError(f"Invalid or duplicate prediction in {path}: {image!r}")
            predictions[image] = (patient, target, score)
    return predictions


def rank_groups(predictions, patient_index):
    ranked = sorted(predictions.values(), key=lambda row: row[2], reverse=True)
    return [
        Counter((patient_index[patient], target) for patient, target, _ in tied)
        for _, tied in groupby(ranked, key=lambda row: row[2])
    ]


def ranking_metrics(groups, weights, positives, negatives):
    """Compute weighted ROC-AUC and average precision at distinct scores."""
    true_positives = false_positives = concordant = precision_sum = 0
    for group in groups:
        new_positives = new_negatives = 0
        for (patient, target), count in group.items():
            if target:
                new_positives += weights[patient] * count
            else:
                new_negatives += weights[patient] * count
        if new_positives:
            concordant += new_positives * (negatives - false_positives - new_negatives / 2)
            true_positives += new_positives
            precision_sum += new_positives * true_positives / (
                true_positives + false_positives + new_negatives
            )
        false_positives += new_negatives
    return concordant / (positives * negatives), precision_sum / positives


def percentile(sorted_values, fraction):
    index = (len(sorted_values) - 1) * fraction
    lower, upper = math.floor(index), math.ceil(index)
    return sorted_values[lower] + (index - lower) * (sorted_values[upper] - sorted_values[lower])


def compare(cnn_path, resnet_path, resamples, seed):
    cnn, resnet = read_predictions(cnn_path), read_predictions(resnet_path)
    if cnn.keys() != resnet.keys() or any(cnn[key][:2] != resnet[key][:2] for key in cnn):
        raise ValueError("Prediction exports must contain the same images, patients, and targets.")

    patient_counts = Counter((patient, target) for patient, target, _ in cnn.values())
    patients = sorted({patient for patient, _ in patient_counts})
    positives = [patient_counts[patient, 1] for patient in patients]
    negatives = [patient_counts[patient, 0] for patient in patients]
    if len(patients) < 2 or not sum(positives) or not sum(negatives):
        raise ValueError("Comparison requires at least two patients and both classes.")
    patient_index = {patient: index for index, patient in enumerate(patients)}
    groups = [rank_groups(model, patient_index) for model in (cnn, resnet)]
    patient_total = len(patients)
    point = [ranking_metrics(model, [1] * patient_total, sum(positives), sum(negatives))
             for model in groups]

    rng = random.Random(seed)
    differences = [[], []]
    for _ in range(resamples):
        weights = [0] * patient_total
        for patient in rng.choices(range(patient_total), k=patient_total):
            weights[patient] += 1
        sample_positives = sum(weight * count for weight, count in zip(weights, positives))
        sample_negatives = sum(weight * count for weight, count in zip(weights, negatives))
        if not sample_positives or not sample_negatives:
            continue
        baseline, pretrained = [
            ranking_metrics(model, weights, sample_positives, sample_negatives)
            for model in groups
        ]
        for values, cnn_value, resnet_value in zip(differences, baseline, pretrained):
            values.append(resnet_value - cnn_value)

    valid = len(differences[0])
    if valid < 2:
        raise ValueError("Fewer than two bootstrap samples contained both classes.")
    print(f"Images: {len(cnn):,}. Patients: {patient_total:,}. Seed: {seed}. "
          f"Valid resamples: {valid:,} of {resamples:,}.")
    print()
    print("| Metric | Custom CNN | ResNet18 | Difference | 95% patient-bootstrap interval |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for name, cnn_value, resnet_value, values in zip(
        ("ROC-AUC", "Average precision"), *point, differences
    ):
        values.sort()
        low, high = percentile(values, 0.025), percentile(values, 0.975)
        print(f"| {name} | {cnn_value:.3f} | {resnet_value:.3f} | "
              f"{resnet_value - cnn_value:+.3f} | {low:+.3f} to {high:+.3f} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, default=Path("results/splits/evaluation"))
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.resamples < 2:
        parser.error("--resamples must be at least 2")
    compare(
        args.evaluation / "cnn_predictions.csv",
        args.evaluation / "resnet18_predictions.csv",
        args.resamples,
        args.seed,
    )


if __name__ == "__main__":
    main()
