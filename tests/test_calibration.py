"""Tests for validation-only post-hoc calibration and selective deferral."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.calibrate_predictions import (
    calibration_metrics,
    evaluate_selective_deferral,
    fit_isotonic_calibrator,
    fit_logit_prior_shift,
    fit_platt_scaling,
    run_calibration_analysis,
)
from skin_project.pipeline import prepare


class CalibrationTests(unittest.TestCase):
    def test_calibrators_reduce_pos_weight_miscalibration_and_preserve_auc(self):
        rng = np.random.default_rng(7)
        n_val, n_test = 2000, 2000
        # Simulate rare-event (2%) binary labels with strong class-weight logit shift (+3.8)
        def make_split(n):
            y = (rng.random(n) < 0.025).astype(int)
            z_true = np.where(y == 1, rng.normal(-1.0, 1.0, n), rng.normal(-3.8, 1.0, n))
            raw_p = 1.0 / (1.0 + np.exp(-(z_true + 3.8)))
            return y, raw_p

        val_y, val_p = make_split(n_val)
        test_y, test_p = make_split(n_test)
        raw_m = calibration_metrics(test_y, test_p)
        self.assertLess(raw_m["brier_skill_score"], 0.0)

        for fitter in (fit_logit_prior_shift, fit_platt_scaling, fit_isotonic_calibrator):
            fn, _ = fitter(val_y, val_p)
            cal_p = fn(test_p)
            cal_m = calibration_metrics(test_y, cal_p)
            self.assertLess(cal_m["brier_score"], raw_m["brier_score"] * 0.25)
            self.assertLess(cal_m["ece"], raw_m["ece"] * 0.25)
            if fitter is not fit_isotonic_calibrator:
                self.assertAlmostEqual(cal_m["roc_auc"], raw_m["roc_auc"], places=10)

    def test_selective_deferral_reduces_false_positives(self):
        # 10 images: 2 positives, 8 negatives; two false positives have high seed disagreement
        y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
        m1 = np.array([0.92, 0.88, 0.90, 0.85, 0.10, 0.12, 0.08, 0.05, 0.11, 0.09])
        m2 = np.array([0.90, 0.86, 0.20, 0.25, 0.11, 0.10, 0.09, 0.06, 0.10, 0.08])
        m3 = np.array([0.91, 0.87, 0.70, 0.70, 0.09, 0.11, 0.07, 0.05, 0.12, 0.07])
        ens = np.mean([m1, m2, m3], axis=0)
        rows, err_auc = evaluate_selective_deferral(
            y, [m1, m2, m3], ens, cutoff=0.5, coverages=(1.0, 0.8)
        )
        self.assertGreater(err_auc["epistemic_std"], 0.9)
        ep_rows = {r["coverage"]: r for r in rows if r["uncertainty_signal"] == "epistemic_std"}
        self.assertEqual(ep_rows[1.0]["retained_fp"], 2)
        self.assertEqual(ep_rows[0.8]["retained_fp"], 0)
        self.assertEqual(ep_rows[0.8]["deferred_false_positives"], 2)

    def test_end_to_end_calibration_analysis_writes_artifacts(self):
        rng = np.random.default_rng(123)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Build synthetic patient metadata (60 patients, 4 images each = 240 images)
            rows = []
            for p in range(60):
                target = 1 if p < 12 else 0
                for j in range(4):
                    rows.append({
                        "image_name": f"IMG_{p:03d}_{j}",
                        "patient_id": f"P_{p:03d}",
                        "target": target,
                    })
            csv_path = root / "train.csv"
            pd.DataFrame(rows).to_csv(csv_path, index=False)
            splits = root / "splits"
            prepare(csv_path, splits)

            val_df = pd.read_csv(splits / "val.csv")
            test_df = pd.read_csv(splits / "test.csv")
            eval_dir = root / "eval"
            eval_dir.mkdir()
            run_dirs = []
            comp_rows = []
            test_members = []
            for seed in (42, 43, 44):
                rdir = root / f"run-seed-{seed}"
                rdir.mkdir()
                run_dirs.append(rdir)
                vp = np.clip(
                    np.where(val_df.target == 1, 0.85, 0.35) + rng.normal(0, 0.08, len(val_df)),
                    0.01, 0.99,
                )
                tp = np.clip(
                    np.where(test_df.target == 1, 0.85, 0.35) + rng.normal(0, 0.08, len(test_df)),
                    0.01, 0.99,
                )
                test_members.append(tp)
                val_out = val_df[["image_name", "patient_id", "target"]].copy()
                val_out["probability"] = vp
                val_out.to_csv(rdir / "validation_predictions.csv", index=False)

                test_out = test_df[["image_name", "patient_id", "target"]].copy()
                test_out["probability"] = tp
                test_out.to_csv(eval_dir / f"run-seed-{seed}_predictions.csv", index=False)
                comp_rows.append({"run": f"run-seed-{seed}", "threshold": 0.6})

            ens_test = np.mean(test_members, axis=0)
            ens_out = test_df[["image_name", "patient_id", "target"]].copy()
            ens_out["probability"] = ens_test
            ens_out.to_csv(eval_dir / "seed-ensemble_predictions.csv", index=False)
            comp_rows.append({"run": "seed-ensemble", "threshold": 0.6})
            pd.DataFrame(comp_rows).to_csv(eval_dir / "comparison.csv", index=False)

            out_dir = root / "cal-out"
            summary = run_calibration_analysis(
                splits, run_dirs, eval_dir, out_dir, replicates=50, seed=42
            )
            self.assertEqual(summary["target_run"], "seed-ensemble")
            for fname in (
                "calibration_summary.json",
                "calibration_comparison.csv",
                "selective_deferral.csv",
                "calibration_reliability.png",
                "report.md",
            ):
                self.assertTrue((out_dir / fname).is_file(), f"Missing {fname}")
            # Platt scaling should beat raw Brier score
            self.assertLess(
                summary["test_metrics"]["platt"]["brier_score"],
                summary["test_metrics"]["raw"]["brier_score"],
            )


if __name__ == "__main__":
    unittest.main()
