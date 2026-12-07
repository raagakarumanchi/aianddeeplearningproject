"""Serve the Lesion Lab website and course-demo API proxies."""
from __future__ import annotations
import os
from secrets import token_hex
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, RedirectResponse, Response

ROOT = Path(__file__).resolve().parent
MAX_UPLOAD_BYTES = 8 * 1024 * 1024
ASSETS = {"foundation.css", "logo.png", "models.js", "robots.txt", "styles.css"}
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)


def _safe_asset(path: str) -> Path | None:
    if path in ASSETS:
        return ROOT / path
    if path.startswith("assets/") and ".." not in path:
        candidate = (ROOT / path).resolve()
        if candidate.is_file() and candidate.is_relative_to(ROOT / "assets"):
            return candidate
    return None


@app.get("/api/evaluation")
def evaluation():
    base_url = os.environ.get("EVALUATION_URL")
    if not base_url:
        raise HTTPException(status_code=503, detail="Evaluation service is unavailable.")
    try:
        with urlopen(f"{base_url.rstrip('/')}/baseline", timeout=5) as upstream:
            return Response(upstream.read(), media_type="application/json")
    except (URLError, TimeoutError) as error:
        raise HTTPException(status_code=502, detail="Evaluation service request failed.") from error


@app.post("/api/predict")
def predict(model: str = Form("resnet18"), image: UploadFile = File(...)):
    base_url = os.environ.get("INFERENCE_URL")
    if not base_url:
        raise HTTPException(status_code=503, detail="Inference service is unavailable.")

    model = model.strip().lower()
    if model not in {"cnn", "resnet18"}:
        raise HTTPException(status_code=400, detail="model must be cnn or resnet18")

    payload = image.file.read(MAX_UPLOAD_BYTES + 1)
    if not payload:
        raise HTTPException(status_code=400, detail="Empty image upload")
    if len(payload) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="Image must be 8MB or smaller")

    boundary = f"LesionLab{token_hex(16)}"
    body = (
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="model"\r\n\r\n'
            f"{model}\r\n"
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="image"; filename="upload"\r\n'
            "Content-Type: application/octet-stream\r\n\r\n"
        ).encode("utf-8")
        + payload
        + f"\r\n--{boundary}--\r\n".encode("utf-8")
    )
    request = Request(
        f"{base_url.rstrip('/')}/predict",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=30) as upstream:
            return Response(
                upstream.read(),
                status_code=upstream.status,
                media_type=upstream.headers.get("Content-Type", "application/json"),
            )
    except HTTPError as error:
        with error:
            if error.code in {400, 503} and error.headers.get_content_type() == "application/json":
                return Response(error.read(), status_code=error.code, media_type="application/json")
        raise HTTPException(status_code=502, detail="Inference service request failed.") from error
    except (URLError, TimeoutError) as error:
        raise HTTPException(status_code=502, detail="Inference service request failed.") from error


@app.api_route("/", methods=["GET", "HEAD"])
def index():
    return FileResponse(ROOT / "index.html")


@app.api_route("/{path:path}", methods=["GET", "HEAD"])
def asset(path: str):
    file_path = _safe_asset(path)
    if file_path is not None:
        return FileResponse(file_path)
    if path == "index.html":
        return RedirectResponse("/", status_code=308)
    return FileResponse(ROOT / "404.html", status_code=404)
