"""Course-demo inference for Lesion Lab (Columbia STAT UN3108)."""

from __future__ import annotations

import io
import json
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


def preprocess(image: Image.Image):
    from torchvision import transforms

    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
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

    import torch

    model = build_model(name)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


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
        net = load_model(name)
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

    tensor = preprocess(pil)
    with torch.no_grad():
        probability = float(net(tensor).flatten().sigmoid().cpu().item())

    threshold = float(THRESHOLDS[name]["threshold"])
    above = probability >= threshold
    return {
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
            "roc_auc": THRESHOLDS[name]["roc_auc"],
            "average_precision": THRESHOLDS[name]["average_precision"],
        },
        "disclaimer": DISCLAIMER,
    }
