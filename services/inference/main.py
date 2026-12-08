"""Course-demo inference for Lesion Lab (Columbia STAT UN3108)."""

from __future__ import annotations

import hashlib
import io
import json
import math
from functools import lru_cache
from pathlib import Path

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

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)


def build_model(name: str):
    from torch import nn
    from torchvision import models

    if name == "cnn":
        return nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
        )
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model


def preprocess(image: Image.Image, size: int = 224):
    from torchvision import transforms

    transform = transforms.Compose(
        [
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    return transform(image.convert("RGB")).unsqueeze(0)


@lru_cache(maxsize=2)
def load_model(name: str):
    weights = ROOT / "weights" / name / "model.pt"
    if not weights.is_file():
        raise FileNotFoundError(str(weights))

    metadata_path = weights.with_name("checkpoint.json")
    metadata = json.loads(metadata_path.read_text()) if metadata_path.is_file() else THRESHOLDS[name]
    checkpoint = weights.read_bytes()
    if (metadata.get("model") != name
            or hashlib.sha256(checkpoint).hexdigest() != metadata.get("model_sha256")):
        raise ValueError("Checkpoint does not match the evaluation metadata")

    import torch

    model = build_model(name)
    state = torch.load(io.BytesIO(checkpoint), map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model, metadata


@app.get("/health")
def health():
    available = {
        name: (ROOT / "weights" / name / "model.pt").is_file() for name in sorted(ALLOWED)
    }
    return {
        "ok": True,
        "demo": "Columbia STAT UN3108",
        "weights": available,
        "disclaimer": DISCLAIMER,
    }


@app.post("/predict")
async def predict(model: str = Form("resnet18"), image: UploadFile = File(...)):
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
        net, metadata = load_model(name)
    except FileNotFoundError:
        return JSONResponse(
            status_code=503,
            content={
                "status": "weights_missing",
                "model": name,
                "message": (
                    f"Demo weights for {name} are not packaged yet. "
                    f"Place the trained checkpoint at services/inference/weights/{name}/model.pt."
                ),
                "disclaimer": DISCLAIMER,
            },
        )
    except Exception as error:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Failed to load model: {error}") from error

    import torch

    tensor = preprocess(pil, metadata["size"])
    with torch.no_grad():
        probability = float(net(tensor).flatten().sigmoid().cpu().item())

    threshold = float(metadata["threshold"])
    above = probability >= threshold
    platt = metadata.get("platt")
    calibrated_probability = None
    if isinstance(platt, dict) and "slope" in platt and "intercept" in platt:
        clipped = min(max(probability, 1e-6), 1.0 - 1e-6)
        logit_p = math.log(clipped / (1.0 - clipped))
        z = float(platt["slope"]) * logit_p + float(platt["intercept"])
        calibrated_probability = round(1.0 / (1.0 + math.exp(-max(min(z, 60.0), -60.0))), 6)
    response = {
        "status": "ok",
        "model": name,
        "probability": round(probability, 6),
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
    if calibrated_probability is not None:
        response["calibrated_probability"] = calibrated_probability
        response["calibration_note"] = (
            "Validation-fitted Platt scaling estimate for educational comparison only; "
            "not clinically calibrated."
        )
    return response
