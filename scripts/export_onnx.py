#!/usr/bin/env python3
"""Export verified PyTorch demo checkpoints to single-file ONNX models with Grad-CAM."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models

ROOT = Path(__file__).resolve().parents[1]
INFERENCE_DIR = ROOT / "services" / "inference"
WEIGHTS_DIR = INFERENCE_DIR / "weights"
THRESHOLDS_PATH = INFERENCE_DIR / "thresholds.json"


def build_model(name: str) -> nn.Module:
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
    if name == "resnet18":
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 1)
        return model
    raise ValueError(f"Unsupported model: {name}")


class InferenceWithGradCAM(nn.Module):
    """Wraps CNN or ResNet18 to output both logit and exact analytical Grad-CAM."""

    def __init__(self, base: nn.Module, name: str, size: int = 224):
        super().__init__()
        self.base = base
        self.name = name
        self.size = size

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.name == "cnn":
            h = x
            for i in range(7):
                h = self.base[i](h)
            act = h  # output of net[6]: Conv2d(32, 64, 3, padding=1)
            post = self.base[7](act)  # ReLU
            pooled = self.base[8](post)  # AdaptiveAvgPool2d(1)
            flat = self.base[9](pooled)  # Flatten
            dropped = self.base[10](flat)  # Dropout (identity in eval)
            logit = self.base[11](dropped)  # Linear(64, 1)
            fc_weight = self.base[11].weight.view(1, -1, 1, 1)
            # Exact d(logit)/d(act) through ReLU -> GAP -> Linear
            grad = fc_weight * (act > 0).to(act.dtype) / (act.shape[2] * act.shape[3])
        else:
            m = self.base
            h = m.conv1(x)
            h = m.bn1(h)
            h = m.relu(h)
            h = m.maxpool(h)
            h = m.layer1(h)
            h = m.layer2(h)
            h = m.layer3(h)
            act = m.layer4(h)  # output of layer4[-1]
            pooled = m.avgpool(act)
            flat = torch.flatten(pooled, 1)
            logit = m.fc(flat)
            fc_weight = m.fc.weight.view(1, -1, 1, 1)
            # Exact d(logit)/d(act) through GAP -> Linear
            grad = fc_weight / (act.shape[2] * act.shape[3])

        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * act).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=(self.size, self.size), mode="bilinear", align_corners=False)
        return logit, cam


def _reference_pytorch_gradcam(net: nn.Module, name: str, tensor: torch.Tensor, size: int) -> np.ndarray:
    target_layer = net.layer4[-1] if name == "resnet18" else net[6]
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    fwd = target_layer.register_forward_hook(lambda _m, _i, out: activations.append(out.detach()))
    bwd = target_layer.register_full_backward_hook(lambda _m, _gi, go: gradients.append(go[0].detach()))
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
        return cam.cpu().numpy()
    finally:
        fwd.remove()
        bwd.remove()
        net.zero_grad(set_to_none=True)


def export_model(name: str, metadata: dict) -> str:
    pt_path = WEIGHTS_DIR / name / "model.pt"
    if not pt_path.is_file():
        raise FileNotFoundError(f"Missing verified checkpoint: {pt_path}")

    checkpoint_bytes = pt_path.read_bytes()
    actual_sha = hashlib.sha256(checkpoint_bytes).hexdigest()
    expected_sha = metadata.get("model_sha256")
    if actual_sha != expected_sha:
        raise ValueError(
            f"SHA-256 mismatch for {pt_path}: got {actual_sha}, expected {expected_sha}"
        )

    base = build_model(name)
    state = torch.load(io.BytesIO(checkpoint_bytes), map_location="cpu", weights_only=True)
    base.load_state_dict(state)
    base.eval()

    size = int(metadata["size"])
    wrapped = InferenceWithGradCAM(base, name, size=size)
    wrapped.eval()

    dummy_input = torch.randn(2, 3, size, size, dtype=torch.float32)

    onnx_path = WEIGHTS_DIR / name / "model.onnx"
    external_data_path = WEIGHTS_DIR / name / "model.onnx.data"
    if external_data_path.exists():
        external_data_path.unlink()

    batch_dim = torch.export.Dim("batch", min=1, max=8)
    torch.onnx.export(
        wrapped,
        (dummy_input,),
        str(onnx_path),
        input_names=["input"],
        output_names=["logit", "cam"],
        dynamic_shapes={"x": {0: batch_dim}},
        opset_version=18,
        do_constant_folding=True,
        external_data=False,
    )

    # Ensure everything is stored in a single self-contained ONNX file
    onnx_model = onnx.load(str(onnx_path), load_external_data=True)
    onnx.checker.check_model(onnx_model)
    onnx.save_model(onnx_model, str(onnx_path), save_as_external_data=False)
    if external_data_path.exists():
        external_data_path.unlink()

    # Parity check against PyTorch for both batch=1, batch=4 (TTA), and Grad-CAM
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    test_batch = torch.randn(4, 3, size, size, dtype=torch.float32)
    with torch.no_grad():
        torch_probs = base(test_batch).flatten().sigmoid().numpy()
    ort_logits, ort_cams = session.run(None, {"input": test_batch.numpy()})
    ort_probs = 1.0 / (1.0 + np.exp(-np.asarray(ort_logits).reshape(-1)))
    prob_diff = float(np.max(np.abs(torch_probs - ort_probs)))
    if prob_diff > 1e-5:
        raise RuntimeError(f"Probability parity failed for {name}: max_diff={prob_diff:.2e}")

    # Verify normalized Grad-CAM parity on sample 0
    ref_cam = _reference_pytorch_gradcam(base, name, test_batch[:1], size)
    ort_cam = np.asarray(ort_cams[0, 0], dtype=np.float32)
    c_min, c_max = float(ort_cam.min()), float(ort_cam.max())
    if c_max - c_min > 1e-8:
        ort_cam = (ort_cam - c_min) / (c_max - c_min)
    else:
        ort_cam = np.zeros_like(ort_cam)
    cam_diff = float(np.max(np.abs(ref_cam - ort_cam)))
    if cam_diff > 1e-4:
        raise RuntimeError(f"Grad-CAM parity failed for {name}: max_diff={cam_diff:.2e}")

    onnx_sha = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
    size_mb = onnx_path.stat().st_size / (1024 * 1024)
    print(
        f"Exported {name} -> {onnx_path.relative_to(ROOT)} "
        f"({size_mb:.2f} MB, sha256={onnx_sha[:12]}..., "
        f"prob_diff={prob_diff:.2e}, cam_diff={cam_diff:.2e})"
    )
    return onnx_sha


def main() -> None:
    thresholds = json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8"))
    for name in ("cnn", "resnet18"):
        onnx_sha = export_model(name, thresholds[name])
        thresholds[name]["onnx_sha256"] = onnx_sha

    THRESHOLDS_PATH.write_text(json.dumps(thresholds, indent=2) + "\n", encoding="utf-8")
    print(f"Updated {THRESHOLDS_PATH.relative_to(ROOT)} with onnx_sha256 digests.")


if __name__ == "__main__":
    main()
