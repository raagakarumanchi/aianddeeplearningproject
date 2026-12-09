import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from scripts.audit_predictions import load_scores, reliability_bins, summarize


class PredictionAuditTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.test = pd.DataFrame({
            "image_name": ["001", "002", "003", "004"],
            "patient_id": ["01", "01", "02", "02"],
            "target": [0, 1, 0, 1],
            "sex": ["female", None, "male", "male"],
        })
        split = self.root / "test.csv"
        self.test.to_csv(split, index=False)
        digest = hashlib.sha256(split.read_bytes()).hexdigest()
        (self.root / "manifest.json").write_text(
            json.dumps({"splits": {"test": {"sha256": digest}}})
        )
        pd.DataFrame({"run": ["baseline"], "threshold": [0.5]}).to_csv(
            self.root / "comparison.csv", index=False
        )
        self.predictions = self.test.assign(probability=[0.1, 0.5, 0.4, 0.9]).iloc[::-1]
        self.prediction_path = self.root / "baseline_predictions.csv"
        self.predictions.to_csv(self.prediction_path, index=False)

    def test_aligns_shuffled_predictions_by_image_and_preserves_ids(self):
        test, scores, cutoffs = load_scores(self.root, self.root)
        self.assertEqual(test.image_name.tolist(), ["001", "002", "003", "004"])
        self.assertEqual(test.patient_id.tolist(), ["01", "01", "02", "02"])
        np.testing.assert_allclose(scores["baseline"], [0.1, 0.5, 0.4, 0.9])
        self.assertEqual(cutoffs, {"baseline": 0.5})

    def test_parsing_preserves_score_just_below_cutoff(self):
        cutoff = 0.09417734788764953
        score = 0.09417734788764952
        (self.root / "comparison.csv").write_text(f"run,threshold\nbaseline,{cutoff}\n")
        self.predictions.loc[0, "probability"] = score
        self.predictions.to_csv(self.prediction_path, index=False)
        _, scores, cutoffs = load_scores(self.root, self.root)
        self.assertEqual(scores["baseline"][0], score)
        self.assertEqual(cutoffs["baseline"], cutoff)
        self.assertLess(scores["baseline"][0], cutoffs["baseline"])

    def test_rejects_confusion_counts_that_disagree_with_scores(self):
        (self.root / "comparison.csv").write_text("run,threshold,fp,fn\nbaseline,0.5,1,0\n")
        with self.assertRaisesRegex(ValueError, "cutoff error counts differ"):
            load_scores(self.root, self.root)

    def test_rejects_label_drift_and_modified_split(self):
        changed = self.predictions.copy()
        changed.loc[0, "target"] = 1
        changed.to_csv(self.prediction_path, index=False)
        with self.assertRaisesRegex(ValueError, "patient IDs or labels differ"):
            load_scores(self.root, self.root)

        split = self.root / "test.csv"
        split.write_bytes(split.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "hash does not match"):
            load_scores(self.root, self.root)

    def test_pairs_bootstrap_samples_and_handles_single_class_subgroups(self):
        test, scores, cutoffs = load_scores(self.root, self.root)
        scores["copy"] = scores["baseline"].copy()
        cutoffs["copy"] = cutoffs["baseline"]
        report = summarize(test, scores, cutoffs, replicates=20, seed=42)

        for difference in report["paired_ranking_differences"]:
            self.assertEqual(difference["95_percent_interval"], [0.0, 0.0])
        point = report["models"]["baseline"]["operating_point"]
        self.assertEqual(point["sensitivity"], 1.0)
        self.assertEqual(point["specificity"], 1.0)
        self.assertEqual(point["95_percent_intervals"]["sensitivity"], [1.0, 1.0])
        missing = next(
            row for row in report["subgroups"]
            if row["group"] == "missing" and row["run"] == "baseline"
        )
        self.assertEqual(missing["true_positives"], 1)
        self.assertEqual(missing["sensitivity"], 1.0)
        self.assertIsNone(missing["specificity"])

    def test_candidate_differences_use_candidate_minus_each_reference(self):
        test, scores, cutoffs = load_scores(self.root, self.root)
        scores["candidate"] = 1 - scores["baseline"]
        cutoffs["candidate"] = 0.5
        scores["copy"] = scores["baseline"].copy()
        cutoffs["copy"] = cutoffs["baseline"]
        report = summarize(test, scores, cutoffs, replicates=20, seed=42,
                           candidate="candidate")

        rows = report["paired_candidate_differences"]
        self.assertEqual(len(rows), 8)
        self.assertEqual({row["reference"] for row in rows}, {"baseline", "copy"})
        self.assertTrue(all(row["run"] == "candidate" for row in rows))
        auc = next(row for row in rows if row["metric"] == "roc_auc")
        self.assertEqual(auc["difference"], -1.0)
        specificity = next(row for row in rows if row["metric"] == "specificity")
        self.assertEqual(specificity["95_percent_interval"], [-1.0, -1.0])

    def test_reliability_bins_include_endpoints(self):
        bins = reliability_bins(np.array([0, 1, 1]), np.array([0.0, 0.1, 1.0]))
        self.assertEqual([row["lower"] for row in bins], [0.0, 0.1, 0.9])
        self.assertEqual([row["images"] for row in bins], [1, 1, 1])
        self.assertEqual(bins[-1]["mean_score"], 1.0)
