"""Course-demo inference for Lesion Lab (Columbia STAT UN3108)."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image

ROOT = Path(__file__).resolve().parent
THRESHOLDS = json.loads((ROOT / "thresholds.json").read_text(encoding="utf-8"))
DISCLAIMER = (
    "Course demo for Columbia University STAT UN3108 (Applied Deep Learning and AI). "
    "Educational only — not a clinically validated diagnostic tool."
)
ALLOWED = {"cnn", "resnet18"}
MAX_BYTES = 8 * 1024 * 1024
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)


def preprocess(image: Image.Image, size: int = 224) -> np.ndarray:
    resized = image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    array = np.asarray(resized, dtype=np.float32) / 255.0
    chw = np.transpose(array, (2, 0, 1))
    normalized = (chw - IMAGENET_MEAN) / IMAGENET_STD
    return np.expand_dims(normalized, axis=0)


def preprocess_tta_batch(image: Image.Image, size: int = 224) -> np.ndarray:
    """Build a 4-view TTA batch: original, H-flip, V-flip, and 180-degree rotation."""
    base = preprocess(image, size)
    return np.concatenate(
        [
            base,
            np.flip(base, axis=3).copy(),
            np.flip(base, axis=2).copy(),
            np.flip(base, axis=(2, 3)).copy(),
        ],
        axis=0,
    )


def sigmoid(logit: float) -> float:
    if logit >= 0:
        z = math.exp(-logit)
        return 1.0 / (1.0 + z)
    z = math.exp(logit)
    return z / (1.0 + z)


def _heatmap_rgb(cam_01: np.ndarray) -> np.ndarray:
    """Map a [0, 1] 2D float array to an RGB uint8 heatmap (dark blue -> amber -> red)."""
    x = np.clip(cam_01, 0.0, 1.0)
    r = np.clip(1.6 * x - 0.15, 0.0, 1.0)
    g = np.clip(1.5 * np.sin(np.pi * x) - 0.15, 0.0, 1.0)
    b = np.clip(1.0 - 1.8 * x, 0.0, 1.0) * 0.65
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def render_gradcam_data_url(cam_2d: np.ndarray, pil: Image.Image, size: int = 224) -> str:
    """Normalize a 2D Grad-CAM map, blend over the lesion image, and return a PNG data URL."""
    cam_np = np.asarray(cam_2d, dtype=np.float32)
    cam_min = float(cam_np.min())
    cam_max = float(cam_np.max())
    if cam_max - cam_min > 1e-8:
        cam_np = (cam_np - cam_min) / (cam_max - cam_min)
    else:
        cam_np = np.zeros_like(cam_np)

    base_rgb = np.asarray(pil.convert("RGB").resize((size, size)), dtype=np.float32)
    heat_rgb = _heatmap_rgb(cam_np).astype(np.float32)
    # Blend stronger where activation is high so low-salience background stays legible.
    alpha = (0.15 + 0.55 * cam_np)[..., None]
    blended = np.clip((1.0 - alpha) * base_rgb + alpha * heat_rgb, 0, 255).astype(np.uint8)

    buf = io.BytesIO()
    Image.fromarray(blended).save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


@lru_cache(maxsize=2)
def load_model(name: str):
    weights = ROOT / "weights" / name / "model.onnx"
    if not weights.is_file():
        raise FileNotFoundError(str(weights))

    metadata_path = weights.with_name("checkpoint.json")
    metadata = (
        json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata_path.is_file()
        else THRESHOLDS[name]
    )
    model_bytes = weights.read_bytes()
    expected_sha = metadata.get("onnx_sha256") or THRESHOLDS[name].get("onnx_sha256")
    if (
        metadata.get("model") != name
        or not expected_sha
        or hashlib.sha256(model_bytes).hexdigest() != expected_sha
    ):
        raise ValueError("ONNX model does not match the evaluation metadata")

    session = ort.InferenceSession(model_bytes, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    return session, input_name, metadata


@app.get("/health")
def health():
    available = {
        name: (ROOT / "weights" / name / "model.onnx").is_file() for name in sorted(ALLOWED)
    }
    return {
        "ok": True,
        "demo": "Columbia STAT UN3108",
        "runtime": "onnxruntime",
        "weights": available,
        "disclaimer": DISCLAIMER,
    }


@app.post("/predict")
async def predict(
    model: str = Form("resnet18"),
    tta: bool = Form(True),
    image: UploadFile = File(...),
):
    name = (model or "resnet18").strip().lower()
    if name not in ALLOWED:
        raise HTTPException(status_code=400, detail="model must be cnn or resnet18")

    payload = await image.read(MAX_BYTES + 1)
    if not payload:
        raise HTTPException(status_code=400, detail="Empty image upload")
    if len(payload) > MAX_BYTES:
        raise HTTPException(status_code=400, detail="Image must be 8MB or smaller")

    try:
        pil = Image.open(io.BytesIO(payload))
        pil.load()
    except Exception as error:  # noqa: BLE001 - return a clean API error
        raise HTTPException(status_code=400, detail="Could not read image file") from error

    try:
        session, input_name, metadata = load_model(name)
    except FileNotFoundError:
        return JSONResponse(
            status_code=503,
            content={
                "status": "weights_missing",
                "model": name,
                "message": (
                    f"Demo weights for {name} are not packaged yet. "
                    f"Export the trained checkpoint to services/inference/weights/{name}/model.onnx."
                ),
                "disclaimer": DISCLAIMER,
            },
        )
    except Exception as error:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Failed to load model: {error}") from error

    size = int(metadata["size"])
    batch = preprocess_tta_batch(pil, size) if tta else preprocess(pil, size)
    outputs = session.run(None, {input_name: batch})
    logits = np.asarray(outputs[0]).reshape(-1)
    probs = [sigmoid(float(v)) for v in logits]
    single_probability = probs[0]
    probability = float(sum(probs) / len(probs))

    gradcam_data_url = None
    if len(outputs) > 1:
        try:
            gradcam_data_url = render_gradcam_data_url(outputs[1][0, 0], pil, size=size)
        except Exception:  # noqa: BLE001 - keep scoring available even if Grad-CAM fails
            gradcam_data_url = None

    threshold = float(metadata["threshold"])
    above = probability >= threshold
    return {
        "status": "ok",
        "model": name,
        "probability": round(probability, 6),
        "single_pass_probability": round(single_probability, 6),
        "tta": bool(tta),
        "tta_views": 4 if tta else 1,
        "gradcam_data_url": gradcam_data_url,
        "threshold": threshold,
        "above_threshold": above,
        "decision": (
            "Score is above the validation-selected threshold"
            if above
            else "Score is below the validation-selected threshold"
        ),
        "held_out": {
            "roc_auc": metadata["roc_auc"],
            "average_precision": metadata["average_precision"],
        },
        "disclaimer": DISCLAIMER,
    }
