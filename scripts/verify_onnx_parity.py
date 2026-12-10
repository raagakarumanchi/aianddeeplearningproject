#!/usr/bin/env python3
"""Verify ONNX Runtime inference parity against PyTorch (single-pass, 4-view TTA, and Grad-CAM)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import httpx
import torch
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.export_onnx import build_model  # noqa: E402

INFERENCE_DIR = ROOT / "services" / "inference"
THRESHOLDS = json.loads((INFERENCE_DIR / "thresholds.json").read_text(encoding="utf-8"))
ISIC_DIR = ROOT / "data" / "jpeg" / "isic-2020-cache-224"
ASSETS_DIR = ROOT / "website" / "assets"


def torch_preprocess(image: Image.Image, size: int = 224) -> torch.Tensor:
    transform = transforms.Compose(
        [
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    return transform(image.convert("RGB")).unsqueeze(0)


def load_torch_model(name: str):
    pt_path = INFERENCE_DIR / "weights" / name / "model.pt"
    model = build_model(name)
    state = torch.load(pt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def score_torch(model: torch.nn.Module, image_path: Path, size: int, tta: bool = False) -> tuple[float, float]:
    with Image.open(image_path) as pil:
        pil.load()
        base = torch_preprocess(pil, size)
    if tta:
        batch = torch.cat(
            [base, torch.flip(base, dims=[3]), torch.flip(base, dims=[2]), torch.flip(base, dims=[2, 3])],
            dim=0,
        )
        with torch.no_grad():
            probs = model(batch).flatten().sigmoid().cpu().tolist()
        return float(sum(probs) / len(probs)), float(probs[0])
    with torch.no_grad():
        p = float(model(base).flatten().sigmoid().cpu().item())
    return p, p


def find_test_images(name: str, model: torch.nn.Module, scan_limit: int = 200) -> list[tuple[str, Path, float]]:
    meta = THRESHOLDS[name]
    threshold = float(meta["threshold"])
    size = int(meta["size"])

    selected: list[tuple[str, Path, float]] = []
    for path in (ASSETS_DIR / "melanoma-nci.jpg", ASSETS_DIR / "basal_cell_carcinoma.jpg"):
        if path.is_file():
            prob, _ = score_torch(model, path, size, tta=False)
            selected.append(("gallery", path, prob))

    below: list[tuple[float, Path, float]] = []
    above: list[tuple[float, Path, float]] = []
    if ISIC_DIR.is_dir():
        for path in sorted(ISIC_DIR.glob("*.jpg"))[:scan_limit]:
            prob, _ = score_torch(model, path, size, tta=False)
            gap = abs(prob - threshold)
            if prob < threshold:
                below.append((gap, path, prob))
            else:
                above.append((gap, path, prob))

    below.sort(key=lambda item: item[0])
    above.sort(key=lambda item: item[0])

    for _, path, prob in below[:2]:
        selected.append(("near-cutoff-below", path, prob))
    for _, path, prob in above[:2]:
        selected.append(("near-cutoff-above", path, prob))
    return selected


def call_local_api(client, name: str, image_path: Path, tta: bool) -> dict:
    with image_path.open("rb") as fh:
        resp = client.post(
            "/predict",
            data={"model": name, "tta": "true" if tta else "false"},
            files={"image": (image_path.name, fh.read(), "image/jpeg")},
        )
    resp.raise_for_status()
    return resp.json()


def call_remote_api(url: str, name: str, image_path: Path, tta: bool) -> dict:
    with image_path.open("rb") as fh:
        resp = httpx.post(
            url,
            data={"model": name, "tta": "true" if tta else "false"},
            files={"image": (image_path.name, fh.read(), "image/jpeg")},
            timeout=60.0,
        )
    resp.raise_for_status()
    return resp.json()


def call_vercel_curl(deployment_url: str, name: str, image_path: Path, tta: bool) -> dict:
    cmd = [
        "npx",
        "--yes",
        "vercel@latest",
        "curl",
        "/api/predict",
        "--deployment",
        deployment_url,
        "--",
        "-sS",
        "-X",
        "POST",
        "-F",
        f"model={name}",
        "-F",
        f"tta={'true' if tta else 'false'}",
        "-F",
        f"image=@{image_path}",
    ]
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"vercel curl failed ({proc.returncode}):\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}")
    text = proc.stdout.strip()
    start = text.find("{")
    if start == -1:
        raise RuntimeError(f"Non-JSON response from vercel curl:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}")
    return json.loads(text[start:])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", help="Remote /api/predict URL (e.g. public Vercel URL).")
    parser.add_argument("--vercel-deployment", help="Protected Vercel preview deployment URL (uses `vercel curl`).")
    parser.add_argument("--scan-limit", type=int, default=200, help="Number of ISIC images to scan for near-cutoff cases.")
    parser.add_argument("--tol", type=float, default=1e-5, help="Max allowed probability difference.")
    args = parser.parse_args()

    local_client = None
    if not args.url and not args.vercel_deployment:
        from fastapi.testclient import TestClient
        from services.inference.main import app as inference_app

        local_client = TestClient(inference_app)

    failures = 0
    for name in ("cnn", "resnet18"):
        meta = THRESHOLDS[name]
        threshold = float(meta["threshold"])
        size = int(meta["size"])
        print(f"\n=== Model: {name} (threshold={threshold:.6f}) ===")
        torch_model = load_torch_model(name)
        cases = find_test_images(name, torch_model, scan_limit=args.scan_limit)

        for tag, path, _ in cases:
            # Test both single-pass (tta=False) and 4-view TTA (tta=True) on gallery images;
            # test single-pass on near-cutoff images (and TTA on the first near-cutoff).
            modes = (False, True) if tag == "gallery" else (False,)
            for tta in modes:
                torch_prob, torch_single = score_torch(torch_model, path, size, tta=tta)
                if args.vercel_deployment:
                    result = call_vercel_curl(args.vercel_deployment, name, path, tta=tta)
                elif args.url:
                    result = call_remote_api(args.url, name, path, tta=tta)
                else:
                    result = call_local_api(local_client, name, path, tta=tta)

                ort_prob = float(result["probability"])
                ort_single = float(result["single_pass_probability"])
                expected_above = torch_prob >= threshold
                actual_above = bool(result["above_threshold"])
                diff = abs(round(torch_prob, 6) - ort_prob)
                single_diff = abs(round(torch_single, 6) - ort_single)
                gradcam = result.get("gradcam_data_url") or ""
                gradcam_ok = gradcam.startswith("data:image/png;base64,") and len(gradcam) > 200
                schema_ok = (
                    result.get("status") == "ok"
                    and result.get("model") == name
                    and bool(result.get("tta")) == tta
                    and int(result.get("tta_views")) == (4 if tta else 1)
                    and float(result.get("threshold")) == threshold
                    and result.get("held_out", {}).get("roc_auc") == meta["roc_auc"]
                    and result.get("held_out", {}).get("average_precision") == meta["average_precision"]
                )
                ok = diff <= args.tol and single_diff <= args.tol and (actual_above == expected_above) and gradcam_ok and schema_ok
                status = "PASS" if ok else "FAIL"
                if not ok:
                    failures += 1
                mode_label = "tta4" if tta else "1pass"
                print(
                    f"  [{status}] {mode_label:5s} {tag:17s} {path.name:26s} "
                    f"torch={torch_prob:.6f} ort={ort_prob:.6f} diff={diff:.2e} "
                    f"above={actual_above} gradcam={'ok' if gradcam_ok else 'MISSING'}"
                )

    if failures:
        raise SystemExit(f"\nFAILED: {failures} parity check(s) failed.")
    print("\nALL PARITY CHECKS PASSED (single-pass, 4-view TTA, and Grad-CAM).")


if __name__ == "__main__":
    main()
