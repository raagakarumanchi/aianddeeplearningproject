"""Serve the Lesion Lab website and course-demo API proxies."""
from __future__ import annotations
import json
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response

ROOT = Path(__file__).resolve().parent
MAX_BYTES = 8 * 1024 * 1024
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
async def predict(
    model: str = Form("resnet18"),
    tta: str = Form("true"),
    image: UploadFile = File(...),
):
    base_url = os.environ.get("INFERENCE_URL")
    if not base_url:
        raise HTTPException(status_code=503, detail="Inference service is unavailable.")

    payload = await image.read(MAX_BYTES + 1)
    if len(payload) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="Image must be 8MB or smaller")

    boundary = "----LesionLabBoundary7MA4YWxkTrZu0gW"
    body = (
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="model"\r\n\r\n'
            f"{model}\r\n"
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="tta"\r\n\r\n'
            f"{tta}\r\n"
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="image"; filename="{image.filename or "upload.jpg"}"\r\n'
            f"Content-Type: {image.content_type or 'application/octet-stream'}\r\n\r\n"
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
            try:
                payload = json.loads(error.read())
            except ValueError:
                payload = None

        if isinstance(payload, dict):
            return JSONResponse(content=payload, status_code=error.code)
        raise HTTPException(
            status_code=error.code, detail="Inference service returned an error."
        ) from error
    except TimeoutError as error:
        raise HTTPException(status_code=504, detail="Inference service timed out.") from error
    except URLError as error:
        if isinstance(error.reason, TimeoutError):
            raise HTTPException(status_code=504, detail="Inference service timed out.") from error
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
