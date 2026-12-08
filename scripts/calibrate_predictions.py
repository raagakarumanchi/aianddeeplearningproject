"""Validation-only post-hoc calibration and ensemble uncertainty deferral analysis.

Fits post-hoc probability calibrators (logit prior-shift, Platt scaling, isotonic
regression) strictly on frozen validation predictions and evaluates transfer to
the untouched held-out test set with paired patient-level bootstrap intervals.
When multiple seed runs are provided, also evaluates epistemic uncertainty and
selective deferral (risk-coverage trade-offs) for false-positive reduction.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

EPS = 1e-6


def _clip_probs(scores):
    return np.clip(np.asarray(scores, dtype=float), EPS, 1.0 - EPS)


def _verify_split(split_dir: Path, split_name: str) -> pd.DataFrame:
    manifest = json.loads((split_dir / "manifest.json").read_text())
    split_path = split_dir / f"{split_name}.csv"
    expected_sha = manifest["splits"][split_name]["sha256"]
    if hashlib.sha256(split_path.read_bytes()).hexdigest() != expected_sha:
        raise ValueError(f"Frozen {split_name} split hash does not match manifest.json")
    frame = pd.read_csv(split_path, dtype={"image_name": str, "patient_id": str})
    keys = ["image_name", "patient_id", "target"]
    if (
        frame[keys].isna().any().any()
        or frame.image_name.duplicated().any()
        or set(frame.target) != {0, 1}
    ):
        raise ValueError(f"{split_name} split must contain unique images, patient IDs, and both classes")
    return frame


def _load_aligned_scores(frame: pd.DataFrame, csv_path: Path) -> np.ndarray:
    preds = pd.read_csv(
        csv_path,
        dtype={"image_name": str, "patient_id": str},
        float_precision="round_trip",
    )
    keys = ["image_name", "patient_id", "target"]
    if preds.image_name.duplicated().any() or set(preds.image_name) != set(frame.image_name):
        raise ValueError(f"{csv_path}: image IDs differ from frozen split")
    aligned = preds.set_index("image_name").loc[frame.image_name].reset_index()
    if not aligned[keys].equals(frame[keys]):
        raise ValueError(f"{csv_path}: patient IDs or labels differ from frozen split")
    values = aligned.probability.to_numpy(dtype=float)
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError(f"{csv_path}: probabilities must be finite and in [0, 1]")
    return values


def fit_logit_prior_shift(val_y: np.ndarray, val_p: np.ndarray):
    """Fit 1-parameter logit intercept shift b to correct class-weight prior distortion."""
    z = logit(_clip_probs(val_p))

    def nll(params):
        b = params[0]
        p = np.clip(expit(z + b), 1e-12, 1.0 - 1e-12)
        return float(-np.mean(val_y * np.log(p) + (1.0 - val_y) * np.log(1.0 - p)))

    res = minimize(nll, x0=np.array([0.0]), method="BFGS")
    bias = float(res.x[0])

    def transform(scores):
        return expit(logit(_clip_probs(scores)) + bias)

    return transform, {"intercept": bias}


def fit_platt_scaling(val_y: np.ndarray, val_p: np.ndarray):
    """Fit 2-parameter Platt scaling (a * logit(p) + b) by minimizing validation NLL."""
    z = logit(_clip_probs(val_p))

    def nll(params):
        a, b = params
        p = np.clip(expit(a * z + b), 1e-12, 1.0 - 1e-12)
        return float(-np.mean(val_y * np.log(p) + (1.0 - val_y) * np.log(1.0 - p)))

    res = minimize(nll, x0=np.array([1.0, 0.0]), bounds=[(1e-4, 20.0), (-20.0, 20.0)], method="L-BFGS-B")
    slope, intercept = float(res.x[0]), float(res.x[1])

    def transform(scores):
        return expit(slope * logit(_clip_probs(scores)) + intercept)

    return transform, {"slope": slope, "intercept": intercept}


def fit_isotonic_calibrator(val_y: np.ndarray, val_p: np.ndarray):
    """Fit non-parametric monotonic isotonic regression on validation scores."""
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(np.asarray(val_p, dtype=float), np.asarray(val_y, dtype=float))

    def transform(scores):
        return np.asarray(iso.predict(np.asarray(scores, dtype=float)), dtype=float)

    return transform, {"thresholds": int(len(iso.X_thresholds_))}


def ece_equal_width(target: np.ndarray, scores: np.ndarray, n_bins: int = 10) -> float:
    bins = np.minimum((scores * n_bins).astype(int), n_bins - 1)
    total = 0.0
    n = len(target)
    for idx in range(n_bins):
        mask = bins == idx
        count = int(mask.sum())
        if count:
            total += count * abs(float(scores[mask].mean()) - float(target[mask].mean()))
    return total / n


def ece_adaptive(target: np.ndarray, scores: np.ndarray, n_bins: int = 10) -> float:
    """Equal-mass (quantile) ECE, better suited for rare-event prevalence."""
    order = np.argsort(scores, kind="mergesort")
    chunks = np.array_split(order, min(n_bins, len(order)))
    total = 0.0
    n = len(target)
    for idx in chunks:
        if len(idx):
            total += len(idx) * abs(float(scores[idx].mean()) - float(target[idx].mean()))
    return total / n


def reliability_bins(target: np.ndarray, scores: np.ndarray, n_bins: int = 10):
    bins = np.minimum((scores * n_bins).astype(int), n_bins - 1)
    rows = []
    for idx in range(n_bins):
        mask = bins == idx
        count = int(mask.sum())
        if count:
            rows.append({
                "lower": idx / n_bins,
                "upper": (idx + 1) / n_bins,
                "images": count,
                "mean_score": float(scores[mask].mean()),
                "melanoma_fraction": float(target[mask].mean()),
            })
    return rows


def calibration_metrics(target: np.ndarray, scores: np.ndarray) -> dict:
    prevalence = float(target.mean())
    brier_ref = prevalence * (1.0 - prevalence)
    brier = float(np.mean((scores - target) ** 2))
    bss = 1.0 - (brier / brier_ref) if brier_ref > 0 else 0.0
    clipped = np.clip(scores, 1e-12, 1.0 - 1e-12)
    return {
        "roc_auc": float(roc_auc_score(target, scores)),
        "average_precision": float(average_precision_score(target, scores)),
        "brier_score": brier,
        "brier_skill_score": float(bss),
        "log_loss": float(log_loss(target, clipped, labels=[0, 1])),
        "ece": float(ece_equal_width(target, scores)),
        "aece": float(ece_adaptive(target, scores)),
        "mean_score": float(scores.mean()),
        "prevalence": prevalence,
        "reliability_bins": reliability_bins(target, scores),
    }


def paired_calibration_bootstrap(
    test_frame: pd.DataFrame,
    raw_scores: np.ndarray,
    calibrated_dict: dict,
    replicates: int = 1000,
    seed: int = 42,
) -> dict:
    """Patient-clustered paired bootstrap 95% CIs for (calibrated - raw) Brier, ECE, and AECE."""
    target = test_frame.target.to_numpy()
    patients = list(test_frame.groupby("patient_id").indices.values())
    rng = np.random.default_rng(seed)
    methods = list(calibrated_dict.keys())
    deltas = {m: [] for m in methods}

    for _ in range(replicates):
        choices = rng.integers(len(patients), size=len(patients))
        idx = np.concatenate([patients[c] for c in choices])
        y = target[idx]
        if y.min() == y.max():
            continue
        raw_s = raw_scores[idx]
        raw_brier = float(np.mean((raw_s - y) ** 2))
        raw_ece = ece_equal_width(y, raw_s)
        raw_aece = ece_adaptive(y, raw_s)
        for m in methods:
            cal_s = calibrated_dict[m][idx]
            deltas[m].append((
                float(np.mean((cal_s - y) ** 2)) - raw_brier,
                ece_equal_width(y, cal_s) - raw_ece,
                ece_adaptive(y, cal_s) - raw_aece,
            ))

    summary = {}
    for m in methods:
        arr = np.asarray(deltas[m])
        if len(arr) < 2:
            raise ValueError("Fewer than two valid bootstrap draws")
        ci = np.percentile(arr, [2.5, 97.5], axis=0)
        summary[m] = {
            "brier_delta_95_ci": [float(ci[0, 0]), float(ci[1, 0])],
            "ece_delta_95_ci": [float(ci[0, 1]), float(ci[1, 1])],
            "aece_delta_95_ci": [float(ci[0, 2]), float(ci[1, 2])],
        }
    return summary


def evaluate_selective_deferral(
    target: np.ndarray,
    member_scores: list,
    ensemble_scores: np.ndarray,
    cutoff: float,
    coverages=(1.0, 0.95, 0.90, 0.85, 0.80, 0.70),
):
    """Evaluate selective deferral ranked by epistemic seed std and predictive entropy."""
    stacked = np.vstack(member_scores)
    epistemic_std = np.std(stacked, axis=0, ddof=1) if stacked.shape[0] > 1 else np.zeros_like(ensemble_scores)
    p = _clip_probs(ensemble_scores)
    entropy = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))
    flagged = ensemble_scores >= cutoff
    is_error = (flagged != (target == 1)).astype(int)

    uncertainty_error_auc = {}
    if len(set(is_error)) == 2:
        uncertainty_error_auc["epistemic_std"] = float(roc_auc_score(is_error, epistemic_std))
        uncertainty_error_auc["predictive_entropy"] = float(roc_auc_score(is_error, entropy))
    if np.std(epistemic_std) > 0 and np.std(entropy) > 0:
        rho, _ = spearmanr(epistemic_std, entropy)
        uncertainty_error_auc["spearman_epistemic_vs_entropy"] = float(rho)

    rows = []
    for signal_name, uncertainty in [("epistemic_std", epistemic_std), ("predictive_entropy", entropy)]:
        order = np.argsort(uncertainty, kind="mergesort")  # lowest uncertainty first
        n = len(target)
        for cov in coverages:
            keep = max(1, int(round(cov * n)))
            kept = order[:keep]
            deferred = order[keep:]
            y_k = target[kept]
            f_k = flagged[kept]
            fp_k = int(np.count_nonzero(f_k & (y_k == 0)))
            fn_k = int(np.count_nonzero(~f_k & (y_k == 1)))
            tp_k = int(np.count_nonzero(f_k & (y_k == 1)))
            tn_k = int(np.count_nonzero(~f_k & (y_k == 0)))
            deferred_melanomas = int(target[deferred].sum()) if len(deferred) else 0
            deferred_fp = int(np.count_nonzero(flagged[deferred] & (target[deferred] == 0))) if len(deferred) else 0
            auc_k = float(roc_auc_score(y_k, ensemble_scores[kept])) if len(set(y_k)) == 2 else None
            rows.append({
                "uncertainty_signal": signal_name,
                "coverage": float(cov),
                "retained_images": int(keep),
                "deferred_images": int(len(deferred)),
                "retained_tp": tp_k,
                "retained_fp": fp_k,
                "retained_fn": fn_k,
                "retained_tn": tn_k,
                "retained_sensitivity": float(tp_k / (tp_k + fn_k)) if (tp_k + fn_k) else None,
                "retained_specificity": float(tn_k / (tn_k + fp_k)) if (tn_k + fp_k) else None,
                "retained_roc_auc": auc_k,
                "deferred_melanomas": deferred_melanomas,
                "deferred_false_positives": deferred_fp,
            })
    return rows, uncertainty_error_auc


def plot_calibration_and_deferral(
    test_target: np.ndarray,
    method_scores: dict,
    deferral_rows: list,
    out_path: Path,
):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    has_deferral = bool(deferral_rows)
    ncols = 2 if has_deferral else 1
    fig = Figure(figsize=(5.5 * ncols, 4.2), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, ncols) if has_deferral else [fig.subplots(1, 1)]

    ax = axes[0]
    ax.plot([0, 1], [0, 1], "--", color="0.55", label="Perfect calibration")
    for label, scores in method_scores.items():
        bins = reliability_bins(test_target, scores)
        ax.plot(
            [b["mean_score"] for b in bins],
            [b["melanoma_fraction"] for b in bins],
            "o-",
            label=label,
        )
    ax.set(
        title="Held-out reliability (fitted on validation only)",
        xlabel="Mean predicted probability",
        ylabel="Observed melanoma fraction",
        xlim=(-0.02, 1.02),
        ylim=(-0.02, 1.02),
    )
    ax.legend(fontsize=8)

    if has_deferral:
        ax2 = axes[1]
        df = pd.DataFrame(deferral_rows)
        for sig, group in df.groupby("uncertainty_signal"):
            ax2.plot(
                group["coverage"] * 100.0,
                group["retained_fp"],
                "o-",
                label=f"{sig} (retained FP)",
            )
        ax2.invert_xaxis()
        ax2.set(
            title="Selective deferral vs. retained false positives",
            xlabel="Automated coverage (%)",
            ylabel="Retained false positives",
        )
        ax2.legend(fontsize=8)

    fig.savefig(out_path, dpi=160)


def run_calibration_analysis(
    splits_dir: Path,
    run_dirs: list,
    evaluation_dir: Path,
    out_dir: Path,
    target_run: str = None,
    replicates: int = 1000,
    seed: int = 42,
):
    val_frame = _verify_split(splits_dir, "val")
    test_frame = _verify_split(splits_dir, "test")
    val_y = val_frame.target.to_numpy()
    test_y = test_frame.target.to_numpy()

    member_val = []
    member_test = []
    run_names = [Path(r).name for r in run_dirs]
    for r, name in zip(run_dirs, run_names):
        member_val.append(_load_aligned_scores(val_frame, Path(r) / "validation_predictions.csv"))
        member_test.append(_load_aligned_scores(test_frame, evaluation_dir / f"{name}_predictions.csv"))

    if target_run is None:
        target_run = "seed-ensemble" if len(run_dirs) > 1 else run_names[0]

    if target_run == "seed-ensemble":
        raw_val = np.mean(member_val, axis=0)
        raw_test = _load_aligned_scores(test_frame, evaluation_dir / "seed-ensemble_predictions.csv")
    elif target_run == "weighted-seed-ensemble":
        cutoffs_json = json.loads((evaluation_dir / "ensemble_cutoffs.json").read_text())
        weight_row = next(r for r in cutoffs_json["matched_sensitivity"] if r["run"] == "weighted-seed-ensemble")
        w = np.array([weight_row["weights"][name] for name in run_names], dtype=float)
        raw_val = np.average(member_val, weights=w, axis=0)
        raw_test = _load_aligned_scores(test_frame, evaluation_dir / "weighted-seed-ensemble_predictions.csv")
    else:
        idx = run_names.index(target_run)
        raw_val = member_val[idx]
        raw_test = member_test[idx]

    comp = pd.read_csv(evaluation_dir / "comparison.csv", float_precision="round_trip")
    cutoff = float(comp.loc[comp["run"] == target_run, "threshold"].iloc[0])

    calibrators = {}
    params = {}
    for name, fitter in [
        ("logit_prior_shift", fit_logit_prior_shift),
        ("platt", fit_platt_scaling),
        ("isotonic", fit_isotonic_calibrator),
    ]:
        fn, meta = fitter(val_y, raw_val)
        calibrators[name] = fn
        params[name] = meta

    val_scores_map = {"raw": raw_val, **{k: fn(raw_val) for k, fn in calibrators.items()}}
    test_scores_map = {"raw": raw_test, **{k: fn(raw_test) for k, fn in calibrators.items()}}

    val_results = {k: calibration_metrics(val_y, s) for k, s in val_scores_map.items()}
    test_results = {k: calibration_metrics(test_y, s) for k, s in test_scores_map.items()}
    bootstrap_cis = paired_calibration_bootstrap(
        test_frame,
        raw_test,
        {k: s for k, s in test_scores_map.items() if k != "raw"},
        replicates=replicates,
        seed=seed,
    )

    deferral_rows, uncertainty_error_auc = ([], {})
    if len(member_test) > 1:
        deferral_rows, uncertainty_error_auc = evaluate_selective_deferral(
            test_y, member_test, raw_test, cutoff
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    plot_path = out_dir / "calibration_reliability.png"
    plot_calibration_and_deferral(test_y, test_scores_map, deferral_rows, plot_path)

    rows = []
    for method in ["raw", "logit_prior_shift", "platt", "isotonic"]:
        m = test_results[method]
        rows.append({
            "method": method,
            "roc_auc": m["roc_auc"],
            "average_precision": m["average_precision"],
            "brier_score": m["brier_score"],
            "brier_skill_score": m["brier_skill_score"],
            "log_loss": m["log_loss"],
            "ece": m["ece"],
            "aece": m["aece"],
            "mean_score": m["mean_score"],
        })
    pd.DataFrame(rows).to_csv(out_dir / "calibration_comparison.csv", index=False)
    if deferral_rows:
        pd.DataFrame(deferral_rows).to_csv(out_dir / "selective_deferral.csv", index=False)

    summary = {
        "target_run": target_run,
        "runs": run_names,
        "cutoff": cutoff,
        "calibrator_parameters": params,
        "validation_metrics": val_results,
        "test_metrics": test_results,
        "paired_test_deltas_vs_raw": bootstrap_cis,
        "uncertainty_error_detection_auc": uncertainty_error_auc,
        "selective_deferral": deferral_rows,
    }
    (out_dir / "calibration_summary.json").write_text(json.dumps(summary, indent=2))

    # Write concise Markdown report
    lines = [
        f"# Post-hoc calibration & uncertainty report ({target_run})",
        "",
        "All calibrators were fitted strictly on the frozen SIIM–ISIC 2020 validation split and evaluated on the untouched held-out test set.",
        "",
        "## Held-out calibration transfer",
        "",
        "| Method | ROC-AUC | Avg Precision | Brier ↓ | Brier Skill ↑ | Log-loss ↓ | ECE ↓ | Adaptive ECE ↓ | Mean score |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['method']} | {r['roc_auc']:.4f} | {r['average_precision']:.4f} "
            f"| {r['brier_score']:.4f} | {r['brier_skill_score']:+.4f} "
            f"| {r['log_loss']:.4f} | {r['ece']:.4f} | {r['aece']:.4f} | {r['mean_score']:.4f} |"
        )
    lines += [
        "",
        "### Paired patient-bootstrap 95% intervals (calibrated minus raw)",
        "",
    ]
    for method, ci in bootstrap_cis.items():
        b_lo, b_hi = ci["brier_delta_95_ci"]
        e_lo, e_hi = ci["ece_delta_95_ci"]
        lines.append(
            f"- **{method}**: Brier Δ `[{b_lo:+.4f}, {b_hi:+.4f}]`, ECE Δ `[{e_lo:+.4f}, {e_hi:+.4f}]`"
        )
    if deferral_rows:
        rho = uncertainty_error_auc.get("spearman_epistemic_vs_entropy")
        rho_text = f" Spearman ρ(epistemic std, entropy) = **{rho:.3f}**." if rho is not None else ""
        lines += [
            "",
            "## Ensemble epistemic uncertainty & selective deferral",
            "",
            f"Error-detection AUROC — epistemic seed std: **{uncertainty_error_auc.get('epistemic_std', 0):.3f}**, "
            f"predictive entropy: **{uncertainty_error_auc.get('predictive_entropy', 0):.3f}**.{rho_text}",
            "",
            "| Signal | Coverage | Retained FP | Retained FN | Deferred melanomas | Deferred FP | Retained ROC-AUC |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for d in deferral_rows:
            auc_str = f"{d['retained_roc_auc']:.4f}" if d["retained_roc_auc"] is not None else "n/a"
            lines.append(
                f"| {d['uncertainty_signal']} | {d['coverage']:.0%} | {d['retained_fp']} "
                f"| {d['retained_fn']} | {d['deferred_melanomas']} | {d['deferred_false_positives']} | {auc_str} |"
            )
    lines += ["", "![Calibration reliability and selective deferral](calibration_reliability.png)", ""]
    (out_dir / "report.md").write_text("\n".join(lines))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=Path, default=Path("results/splits"))
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--target-run", default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    summary = run_calibration_analysis(
        args.splits,
        args.runs,
        args.evaluation,
        args.out,
        target_run=args.target_run,
        replicates=args.bootstrap,
        seed=args.seed,
    )
    print(json.dumps(summary["test_metrics"], indent=2))


if __name__ == "__main__":
    main()
