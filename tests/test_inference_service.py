import base64
import io
import os
import unittest
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from scripts.clinical_audit import (
    brier_score,
    expected_calibration_error,
    fit_platt_scaling,
    mcnemar_test,
    probs_to_logits,
)
from services.inference.main import app as inference_app
from website.main import app as website_app


def _make_jpeg_bytes(color=(160, 95, 80), size=(64, 64)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="JPEG")
    return buf.getvalue()


class InferenceServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(inference_app)
        cls.sample_jpg = _make_jpeg_bytes()

    def test_health_reports_onnx_runtime_and_both_models(self):
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertTrue(body["ok"])
        self.assertEqual(body["runtime"], "onnxruntime")
        self.assertEqual(body["weights"], {"cnn": True, "resnet18": True})

    def test_predict_cnn_single_and_tta_return_valid_gradcam(self):
        for tta_val, expected_views in (("false", 1), ("true", 4)):
            with self.subTest(tta=tta_val):
                resp = self.client.post(
                    "/predict",
                    data={"model": "cnn", "tta": tta_val},
                    files={"image": ("lesion.jpg", self.sample_jpg, "image/jpeg")},
                )
                self.assertEqual(resp.status_code, 200)
                body = resp.json()
                self.assertEqual(body["status"], "ok")
                self.assertEqual(body["model"], "cnn")
                self.assertEqual(body["tta_views"], expected_views)
                self.assertGreaterEqual(body["probability"], 0.0)
                self.assertLessEqual(body["probability"], 1.0)
                data_url = body["gradcam_data_url"]
                self.assertTrue(data_url.startswith("data:image/png;base64,"))
                raw_png = base64.b64decode(data_url.split(",", 1)[1])
                with Image.open(io.BytesIO(raw_png)) as cam_img:
                    self.assertEqual(cam_img.size, (224, 224))

    def test_predict_resnet18_returns_valid_schema(self):
        resp = self.client.post(
            "/predict",
            data={"model": "resnet18", "tta": "false"},
            files={"image": ("lesion.jpg", self.sample_jpg, "image/jpeg")},
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["model"], "resnet18")
        self.assertEqual(body["probability"], body["single_pass_probability"])

    def test_predict_rejects_invalid_model_and_bad_uploads(self):
        bad_model = self.client.post(
            "/predict",
            data={"model": "efficientnet", "tta": "false"},
            files={"image": ("lesion.jpg", self.sample_jpg, "image/jpeg")},
        )
        self.assertEqual(bad_model.status_code, 400)

        empty_img = self.client.post(
            "/predict",
            data={"model": "cnn", "tta": "false"},
            files={"image": ("empty.jpg", b"", "image/jpeg")},
        )
        self.assertEqual(empty_img.status_code, 400)

        corrupt_img = self.client.post(
            "/predict",
            data={"model": "cnn", "tta": "false"},
            files={"image": ("bad.jpg", b"not-an-image", "image/jpeg")},
        )
        self.assertEqual(corrupt_img.status_code, 400)


class WebsiteProxyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(website_app)

    def test_serves_index_assets_and_blocks_traversal(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.client.get("/models.js").status_code, 200)
        self.assertEqual(self.client.get("/assets/../main.py").status_code, 404)

    def test_api_routes_fail_cleanly_without_upstream_env(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(self.client.get("/api/evaluation").status_code, 503)
            resp = self.client.post(
                "/api/predict",
                data={"model": "cnn", "tta": "true"},
                files={"image": ("lesion.jpg", _make_jpeg_bytes(), "image/jpeg")},
            )
            self.assertEqual(resp.status_code, 503)


class ClinicalAuditTests(unittest.TestCase):
    def test_platt_scaling_reduces_calibration_error_on_skewed_logits(self):
        rng = np.random.default_rng(7)
        y = (rng.random(500) < 0.05).astype(np.int64)
        # Simulate class-weighted logits shifted up by +2.5
        base_probs = np.where(y == 1, 0.75, 0.35)
        uncal_ece = expected_calibration_error(y, base_probs)
        logits = probs_to_logits(base_probs)
        a, b = fit_platt_scaling(logits, y)
        cal_probs = 1.0 / (1.0 + np.exp(-(a * logits + b)))
        self.assertLess(expected_calibration_error(y, cal_probs), uncal_ece)
        self.assertLess(brier_score(y, cal_probs), brier_score(y, base_probs))

    def test_mcnemar_counts_and_symmetry(self):
        y = np.array([1, 1, 0, 0, 0])
        a = np.array([1, 0, 0, 0, 1])  # right on 0,2,3; wrong on 1,4
        b = np.array([0, 1, 0, 0, 0])  # right on 1,2,3,4; wrong on 0
        res = mcnemar_test(y, a, b)
        self.assertEqual(res["a_right_b_wrong"], 1)
        self.assertEqual(res["a_wrong_b_right"], 2)
        self.assertEqual(res["discordant_pairs"], 3)
