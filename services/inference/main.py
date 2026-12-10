"""Course-demo inference for Lesion Lab (Columbia STAT UN3108)."""

from __future__ import annotations

import base64
import hashlib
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


def preprocess_tta_batch(image: Image.Image, size: int = 224):
    """Build a 4-view TTA batch: original, H-flip, V-flip, and 180-degree rotation."""
    import torch

    base = preprocess(image, size)
    return torch.cat(
        [
            base,
            torch.flip(base, dims=[3]),
            torch.flip(base, dims=[2]),
            torch.flip(base, dims=[2, 3]),
        ],
        dim=0,
    )


def _heatmap_rgb(cam_01):
    """Map a [0, 1] 2D float array to an RGB uint8 heatmap (dark blue -> amber -> red)."""
    import numpy as np

    x = np.clip(cam_01, 0.0, 1.0)
    r = np.clip(1.6 * x - 0.15, 0.0, 1.0)
    g = np.clip(1.5 * np.sin(np.pi * x) - 0.15, 0.0, 1.0)
    b = np.clip(1.0 - 1.8 * x, 0.0, 1.0) * 0.65
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def generate_gradcam_data_url(net, name: str, pil: Image.Image, tensor, size: int = 224) -> str:
    """Compute a Grad-CAM overlay on the final conv block and return a PNG data URL."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    target_layer = net.layer4[-1] if name == "resnet18" else net[6]
    activations = []
    gradients = []

    def _save_act(_module, _inp, output):
        activations.append(output.detach())

    def _save_grad(_module, _grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    fwd_handle = target_layer.register_forward_hook(_save_act)
    bwd_handle = target_layer.register_full_backward_hook(_save_grad)
    try:
        net.zero_grad(set_to_none=True)
        with torch.enable_grad():
            inp = tensor.detach().clone().requires_grad_(True)
            logit = net(inp).flatten()[0]
            logit.backward()

        act = activations[0]
        grad = gradients[0]
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * act).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=(size, size), mode="bilinear", align_corners=False)[0, 0]
        cam_min = float(cam.min())
        cam_max = float(cam.max())
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = torch.zeros_like(cam)
        cam_np = cam.cpu().numpy()
    finally:
        fwd_handle.remove()
        bwd_handle.remove()
        net.zero_grad(set_to_none=True)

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

    size = int(metadata["size"])
    if tta:
        batch = preprocess_tta_batch(pil, size)
        with torch.no_grad():
            probs = net(batch).flatten().sigmoid().cpu().tolist()
        single_probability = float(probs[0])
        probability = float(sum(probs) / len(probs))
        tensor = batch[:1]
    else:
        tensor = preprocess(pil, size)
        with torch.no_grad():
            single_probability = float(net(tensor).flatten().sigmoid().cpu().item())
        probability = single_probability

    gradcam_data_url = None
    try:
        gradcam_data_url = generate_gradcam_data_url(net, name, pil, tensor, size=size)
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
