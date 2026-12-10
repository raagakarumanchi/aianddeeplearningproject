#!/usr/bin/env python3
"""Post-hoc patient-clustered calibration, subgroup audit, and McNemar comparison."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "results" / "splits" / "evaluation"
CNN_CSV = EVAL_DIR / "cnn_predictions.csv"
RESNET_CSV = EVAL_DIR / "resnet18_predictions.csv"


def load_predictions(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"Empty predictions file: {path}")
    return rows


def roc_auc_score(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    pos = int((y_true == 1).sum())
    neg = int((y_true == 0).sum())
    if pos == 0 or neg == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_y = y_true[order]
    # Average ranks for ties
    ranks = np.empty(len(scores), dtype=np.float64)
    i = 0
    while i < len(scores):
        j = i + 1
        while j < len(scores) and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    pos_rank_sum = float(ranks[sorted_y == 1].sum())
    return (pos_rank_sum - pos * (pos + 1) / 2.0) / (pos * neg)


def average_precision_score(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    pos = int((y_true == 1).sum())
    if pos == 0:
        return None
    order = np.argsort(-scores, kind="mergesort")
    sorted_y = y_true[order]
    tp = np.cumsum(sorted_y)
    precision = tp / np.arange(1, len(sorted_y) + 1)
    return float((precision * sorted_y).sum() / pos)


def brier_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    return float(np.mean((probs - y_true) ** 2))


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for idx in range(n_bins):
        lo, hi = edges[idx], edges[idx + 1]
        if idx == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        count = int(mask.sum())
        if count == 0:
            continue
        ece += (count / n) * abs(float(y_true[mask].mean()) - float(probs[mask].mean()))
    return float(ece)


def probs_to_logits(probs: np.ndarray) -> np.ndarray:
    clipped = np.clip(probs, 1e-7, 1.0 - 1e-7)
    return np.log(clipped / (1.0 - clipped))


def fit_platt_scaling(logits: np.ndarray, y_true: np.ndarray, l2: float = 1e-4) -> tuple[float, float]:
    """Fit logistic calibration sigma(a * logit + b) via Newton-Raphson."""
    a, b = 1.0, 0.0
    for _ in range(50):
        z = np.clip(a * logits + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        w = np.maximum(p * (1.0 - p), 1e-8)
        g_a = float(np.sum((p - y_true) * logits) + l2 * (a - 1.0))
        g_b = float(np.sum(p - y_true) + l2 * b)
        h_aa = float(np.sum(w * logits * logits) + l2)
        h_ab = float(np.sum(w * logits))
        h_bb = float(np.sum(w) + l2)
        det = h_aa * h_bb - h_ab * h_ab
        if abs(det) < 1e-12:
            break
        da = (h_bb * g_a - h_ab * g_b) / det
        db = (-h_ab * g_a + h_aa * g_b) / det
        a -= da
        b -= db
        if abs(da) < 1e-7 and abs(db) < 1e-7:
            break
    return float(a), float(b)


def patient_clustered_cv_platt(
    logits: np.ndarray, y_true: np.ndarray, patients: np.ndarray, n_folds: int = 5, seed: int = 42
) -> np.ndarray:
    """Out-of-fold Platt scaling grouped strictly by patient_id."""
    unique_patients = np.array(sorted(set(patients)))
    rng = np.random.default_rng(seed)
    shuffled = unique_patients.copy()
    rng.shuffle(shuffled)
    folds = np.array_split(shuffled, n_folds)

    oof_probs = np.empty(len(y_true), dtype=np.float64)
    for fold_patients in folds:
        test_mask = np.isin(patients, fold_patients)
        train_mask = ~test_mask
        a, b = fit_platt_scaling(logits[train_mask], y_true[train_mask])
        z = np.clip(a * logits[test_mask] + b, -30.0, 30.0)
        oof_probs[test_mask] = 1.0 / (1.0 + np.exp(-z))
    return oof_probs


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """McNemar's test comparing correctness of two models on identical images."""
    correct_a = pred_a == y_true
    correct_b = pred_b == y_true
    b_only = int(np.sum(correct_a & ~correct_b))  # A right, B wrong
    c_only = int(np.sum(~correct_a & correct_b))  # A wrong, B right
    discordant = b_only + c_only
    if discordant == 0:
        chi2 = 0.0
        p_value = 1.0
    else:
        chi2 = ((abs(b_only - c_only) - 1.0) ** 2) / discordant
        p_value = math.erfc(math.sqrt(chi2 / 2.0))
    return {
        "a_right_b_wrong": b_only,
        "a_wrong_b_right": c_only,
        "discordant_pairs": discordant,
        "chi2_continuity_corrected": float(chi2),
        "p_value": float(p_value),
    }


def age_bucket(raw_age: str) -> str:
    if not raw_age:
        return "unknown"
    try:
        age = float(raw_age)
    except ValueError:
        return "unknown"
    if age < 40:
        return "<40"
    if age < 60:
        return "40-59"
    return "60+"


def subgroup_metrics(
    rows: list[dict], y_true: np.ndarray, probs: np.ndarray, field_fn
) -> dict[str, dict]:
    groups: dict[str, list[int]] = {}
    for idx, row in enumerate(rows):
        key = field_fn(row)
        groups.setdefault(key, []).append(idx)

    out: dict[str, dict] = {}
    for key in sorted(groups):
        idxs = np.array(groups[key], dtype=int)
        sub_y = y_true[idxs]
        sub_p = probs[idxs]
        sub_patients = len({rows[i]["patient_id"] for i in idxs})
        out[key] = {
            "images": int(len(idxs)),
            "patients": sub_patients,
            "positives": int(sub_y.sum()),
            "roc_auc": roc_auc_score(sub_y, sub_p),
            "average_precision": average_precision_score(sub_y, sub_p),
        }
    return out


def main() -> None:
    cnn_rows = load_predictions(CNN_CSV)
    res_rows = load_predictions(RESNET_CSV)

    cnn_by_img = {r["image_name"]: r for r in cnn_rows}
    res_by_img = {r["image_name"]: r for r in res_rows}
    if set(cnn_by_img) != set(res_by_img):
        raise ValueError("Image sets differ between CNN and ResNet18 predictions")

    ordered_names = [r["image_name"] for r in res_rows]
    aligned_cnn = [cnn_by_img[name] for name in ordered_names]
    aligned_res = [res_by_img[name] for name in ordered_names]

    y_true = np.array([int(r["target"]) for r in aligned_res], dtype=np.int64)
    patients = np.array([r["patient_id"] for r in aligned_res])
    prevalence = float(y_true.mean())
    prevalence_brier = prevalence * (1.0 - prevalence)

    models_out: dict[str, dict] = {}
    preds_binary: dict[str, np.ndarray] = {}
    for name, rows in (("cnn", aligned_cnn), ("resnet18", aligned_res)):
        probs = np.array([float(r["probability"]) for r in rows], dtype=np.float64)
        preds = np.array([int(r["prediction"]) for r in rows], dtype=np.int64)
        preds_binary[name] = preds
        logits = probs_to_logits(probs)
        calibrated_probs = patient_clustered_cv_platt(logits, y_true, patients, n_folds=5, seed=42)

        models_out[name] = {
            "uncalibrated": {
                "roc_auc": roc_auc_score(y_true, probs),
                "average_precision": average_precision_score(y_true, probs),
                "brier_score": brier_score(y_true, probs),
                "ece": expected_calibration_error(y_true, probs),
            },
            "platt_5fold_patient_cv": {
                "roc_auc": roc_auc_score(y_true, calibrated_probs),
                "average_precision": average_precision_score(y_true, calibrated_probs),
                "brier_score": brier_score(y_true, calibrated_probs),
                "ece": expected_calibration_error(y_true, calibrated_probs),
            },
            "subgroups": {
                "sex": subgroup_metrics(rows, y_true, probs, lambda r: (r.get("sex") or "unknown").strip() or "unknown"),
                "age_group": subgroup_metrics(rows, y_true, probs, lambda r: age_bucket(r.get("age_approx", ""))),
                "anatomical_site": subgroup_metrics(
                    rows,
                    y_true,
                    probs,
                    lambda r: (r.get("anatom_site_general_challenge") or "unknown").strip() or "unknown",
                ),
            },
        }

    mcnemar = mcnemar_test(y_true, preds_binary["resnet18"], preds_binary["cnn"])

    report = {
        "images": int(len(y_true)),
        "patients": int(len(set(patients))),
        "positives": int(y_true.sum()),
        "prevalence": prevalence,
        "prevalence_reference_brier": prevalence_brier,
        "models": models_out,
        "mcnemar_resnet18_vs_cnn": mcnemar,
    }

    out_json = EVAL_DIR / "clinical_audit.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Write concise Markdown summary
    lines = [
        "# Clinical Subgroup, Calibration & Paired Error Audit",
        "",
        f"Evaluated on **{report['images']:,} held-out SIIM-ISIC 2020 images** "
        f"(**{report['patients']} patients**, **{report['positives']} melanomas**, "
        f"prevalence **{prevalence:.2%}**, prevalence-only Brier `{prevalence_brier:.4f}`).",
        "",
        "## 1. Post-Hoc Patient-Clustered Platt Calibration (5-Fold Patient CV)",
        "",
        "| Model | Uncal Brier | Calibrated Brier | Uncal ECE | Calibrated ECE | ROC-AUC (Uncal -> Cal) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name in ("cnn", "resnet18"):
        u = models_out[name]["uncalibrated"]
        c = models_out[name]["platt_5fold_patient_cv"]
        lines.append(
            f"| {name} | {u['brier_score']:.4f} | **{c['brier_score']:.4f}** | "
            f"{u['ece']:.4f} | **{c['ece']:.4f}** | {u['roc_auc']:.3f} -> {c['roc_auc']:.3f} |"
        )

    lines.extend([
        "",
        "## 2. Paired McNemar's Test (ResNet18 vs. Custom CNN at Validation Cutoffs)",
        "",
        f"- ResNet18 right / CNN wrong: **{mcnemar['a_right_b_wrong']:,}**",
        f"- ResNet18 wrong / CNN right: **{mcnemar['a_wrong_b_right']:,}**",
        f"- Continuity-corrected χ² = **{mcnemar['chi2_continuity_corrected']:.1f}** (`p = {mcnemar['p_value']:.2e}`)",
        "",
        "## 3. Subgroup Performance (ResNet18 vs. Custom CNN)",
        "",
        "| Subgroup | Images | Positives | CNN ROC-AUC | ResNet18 ROC-AUC | ResNet18 AP |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for group_name in ("sex", "age_group", "anatomical_site"):
        cnn_sub = models_out["cnn"]["subgroups"][group_name]
        res_sub = models_out["resnet18"]["subgroups"][group_name]
        for key, stats in res_sub.items():
            c_auc = cnn_sub[key]["roc_auc"]
            r_auc = stats["roc_auc"]
            r_ap = stats["average_precision"]
            c_str = f"{c_auc:.3f}" if c_auc is not None else "—"
            r_str = f"{r_auc:.3f}" if r_auc is not None else "—"
            ap_str = f"{r_ap:.3f}" if r_ap is not None else "—"
            lines.append(
                f"| {group_name}: `{key}` | {stats['images']:,} | {stats['positives']} | {c_str} | {r_str} | {ap_str} |"
            )

    out_md = EVAL_DIR / "clinical_audit.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_json.relative_to(ROOT)} and {out_md.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
