"""Audit frozen SIIM–ISIC predictions without loading images or weights."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def load_scores(split_dir, evaluation_dir):
    manifest = json.loads((split_dir / "manifest.json").read_text())
    split_path = split_dir / "test.csv"
    if hashlib.sha256(split_path.read_bytes()).hexdigest() != manifest["splits"]["test"]["sha256"]:
        raise ValueError("Frozen test split hash does not match the manifest")
    test = pd.read_csv(split_path, dtype={"image_name": str, "patient_id": str})
    keys = ["image_name", "patient_id", "target"]
    if (test[keys].isna().any().any() or test.image_name.duplicated().any()
            or set(test.target) != {0, 1}):
        raise ValueError("Test split must contain unique images, patient IDs and both binary labels")

    scores = {}
    cutoffs = {}
    for row in pd.read_csv(evaluation_dir / "comparison.csv", float_precision="round_trip").itertuples(index=False):
        if row.run in scores:
            raise ValueError(f"Duplicate run name: {row.run}")
        predictions = pd.read_csv(
            evaluation_dir / f"{row.run}_predictions.csv",
            dtype={"image_name": str, "patient_id": str},
            float_precision="round_trip",
        )
        if predictions.image_name.duplicated().any() or set(predictions.image_name) != set(test.image_name):
            raise ValueError(f"{row.run}: prediction image IDs differ from the frozen test split")
        aligned = predictions.set_index("image_name").loc[test.image_name].reset_index()
        if not aligned[keys].equals(test[keys]):
            raise ValueError(f"{row.run}: patient IDs or labels differ from the frozen test split")
        values = aligned.probability.to_numpy(dtype=float)
        if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
            raise ValueError(f"{row.run}: scores must be finite and in [0, 1]")
        if not 0 <= row.threshold <= 1:
            raise ValueError(f"{row.run}: cutoff must be in [0, 1]")
        flagged = values >= row.threshold
        false_positives = int(np.count_nonzero(flagged & (test.target.to_numpy() == 0)))
        false_negatives = int(np.count_nonzero(~flagged & (test.target.to_numpy() == 1)))
        if ((hasattr(row, "fp") and row.fp != false_positives)
                or (hasattr(row, "fn") and row.fn != false_negatives)):
            raise ValueError(f"{row.run}: cutoff error counts differ from comparison.csv")
        scores[row.run] = values
        cutoffs[row.run] = row.threshold
    if not scores:
        raise ValueError("No runs found in comparison.csv")
    return test, scores, cutoffs


def reliability_bins(target, scores):
    # Left-closed bins, with the last bin also containing an exact score of 1.
    bins = np.minimum((scores * 10).astype(int), 9)
    rows = []
    for index in range(10):
        selected = bins == index
        count = int(selected.sum())
        if count:
            rows.append({
                "lower": index / 10,
                "upper": (index + 1) / 10,
                "images": count,
                "mean_score": float(scores[selected].mean()),
                "melanoma_fraction": float(target[selected].mean()),
            })
    return rows


def ranking_metrics(target, scores):
    return np.array([roc_auc_score(target, scores), average_precision_score(target, scores)])


def operating_point(target, flagged):
    return np.array([
        flagged[target == 1].mean(),
        1 - flagged[target == 0].mean(),
    ])


def bootstrap_metrics(test, scores, cutoffs, replicates, seed):
    # Sample complete patients with replacement. Every model uses the same draw.
    target = test.target.to_numpy()
    patients = list(test.groupby("patient_id").indices.values())
    rng = np.random.default_rng(seed)
    flagged = {name: values >= cutoffs[name] for name, values in scores.items()}
    draws = []
    for _ in range(replicates):
        choices = rng.integers(len(patients), size=len(patients))
        indices = np.concatenate([patients[index] for index in choices])
        sampled_target = target[indices]
        if sampled_target.min() == sampled_target.max():
            continue
        draws.append([
            np.concatenate((
                ranking_metrics(sampled_target, values[indices]),
                operating_point(sampled_target, flagged[name][indices]),
            ))
            for name, values in scores.items()
        ])
    if len(draws) < 2:
        raise ValueError("Fewer than two bootstrap samples contained both classes")
    return np.array(draws)


def summarize(test, scores, cutoffs, replicates, seed, candidate=None):
    if candidate is not None and (candidate not in scores or len(scores) < 2):
        raise ValueError("Candidate comparisons require a named run and at least one reference")
    target = test.target.to_numpy()
    prevalence = float(target.mean())
    draws = bootstrap_metrics(test, scores, cutoffs, replicates, seed)
    names = list(scores)
    metric_names = ["roc_auc", "average_precision"]
    operating_names = ["sensitivity", "specificity"]
    ranking_count = len(metric_names)
    metrics = {}
    for index, (name, values) in enumerate(scores.items()):
        bins = reliability_bins(target, values)
        point = operating_point(target, values >= cutoffs[name])
        intervals = np.percentile(draws[:, index], [2.5, 97.5], axis=0).T.tolist()
        metrics[name] = {
            **dict(zip(metric_names, ranking_metrics(target, values))),
            "ranking_95_percent_intervals": dict(zip(metric_names, intervals[:ranking_count])),
            "operating_point": {
                **dict(zip(operating_names, point)),
                "95_percent_intervals": dict(zip(operating_names, intervals[ranking_count:])),
            },
            "brier_score": float(np.mean((values - target) ** 2)),
            "ece": sum(
                row["images"] * abs(row["mean_score"] - row["melanoma_fraction"])
                for row in bins
            ) / len(target),
            "reliability_bins": bins,
            "cutoff": cutoffs[name],
        }

    differences = []
    for index, name in enumerate(names[1:], 1):
        for metric_index, metric in enumerate(metric_names):
            gap = draws[:, index, metric_index] - draws[:, 0, metric_index]
            differences.append({
                "run": name,
                "reference": names[0],
                "metric": metric,
                "difference": metrics[name][metric] - metrics[names[0]][metric],
                "95_percent_interval": np.percentile(gap, [2.5, 97.5]).tolist(),
            })

    candidate_differences = []
    if candidate is not None:
        candidate_index = names.index(candidate)
        candidate_point = metrics[candidate] | metrics[candidate]["operating_point"]
        for index, name in enumerate(names):
            if name == candidate:
                continue
            reference_point = metrics[name] | metrics[name]["operating_point"]
            gaps = draws[:, candidate_index] - draws[:, index]
            intervals = np.percentile(gaps, [2.5, 97.5], axis=0).T.tolist()
            for metric, interval in zip(metric_names + operating_names, intervals):
                candidate_differences.append({
                    "run": candidate,
                    "reference": name,
                    "metric": metric,
                    "difference": candidate_point[metric] - reference_point[metric],
                    "95_percent_interval": interval,
                })

    subgroups = []
    for field in ("sex", "anatom_site_general_challenge"):
        if field not in test:
            continue
        for label, indices in test.groupby(field, dropna=False).indices.items():
            group_target = target[indices]
            positives = int(group_target.sum())
            negatives = len(indices) - positives
            for name, values in scores.items():
                flagged = values[indices] >= cutoffs[name]
                true_positives = int(flagged[group_target == 1].sum())
                false_positives = int(flagged[group_target == 0].sum())
                subgroups.append({
                    "field": field,
                    "group": "missing" if pd.isna(label) else label,
                    "run": name,
                    "images": len(indices),
                    "patients": int(test.patient_id.iloc[indices].nunique()),
                    "positives": positives,
                    "true_positives": true_positives,
                    "false_positives": false_positives,
                    "sensitivity": true_positives / positives if positives else None,
                    "specificity": 1 - false_positives / negatives if negatives else None,
                })

    report = {
        "images": len(test),
        "patients": int(test.patient_id.nunique()),
        "positive_images": int(target.sum()),
        "prevalence": prevalence,
        "prevalence_reference_brier": prevalence * (1 - prevalence),
        "bootstrap": {"seed": seed, "requested": replicates, "retained": len(draws)},
        "models": metrics,
        "paired_ranking_differences": differences,
        "subgroups": subgroups,
    }
    if candidate is not None:
        report["paired_candidate_differences"] = candidate_differences
    return report


def plot_reliability(models, path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(9, 4), layout="constrained")
    FigureCanvasAgg(figure)
    reliability, counts = figure.subplots(1, 2)
    reliability.plot([0, 1], [0, 1], "--", color="0.55", label="Perfect calibration")
    for name, model in models.items():
        bins = model["reliability_bins"]
        means = [row["mean_score"] for row in bins]
        line, = reliability.plot(
            means, [row["melanoma_fraction"] for row in bins], "o-", label=name,
        )
        counts.plot(means, [row["images"] for row in bins], "o-", color=line.get_color())
    reliability.set(xlabel="Mean score in bin", ylabel="Observed melanoma fraction",
                    xlim=(-0.02, 1.02), ylim=(-0.02, 1.02), title="Reliability")
    reliability.legend()
    counts.set(xlabel="Mean score in bin", ylabel="Images in bin", yscale="log",
               xlim=(-0.02, 1.02), title="Bin sizes")
    figure.savefig(path, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=Path, default=Path("results/splits"))
    parser.add_argument("--evaluation", type=Path, default=Path("results/splits/evaluation"))
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reliability-plot", type=Path, help="Save a reliability figure")
    parser.add_argument("--candidate", help="Compare this run with every other run")
    args = parser.parse_args()
    if args.bootstrap < 2 or args.seed < 0:
        parser.error("--bootstrap must be at least 2 and --seed must be nonnegative")
    test, scores, cutoffs = load_scores(args.splits, args.evaluation)
    result = summarize(test, scores, cutoffs, args.bootstrap, args.seed, candidate=args.candidate)
    if args.reliability_plot:
        plot_reliability(result["models"], args.reliability_plot)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
