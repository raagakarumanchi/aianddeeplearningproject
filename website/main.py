"""Serve the Lesion Lab website and its aggregate evaluation endpoint."""

import os
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, RedirectResponse, Response

ROOT = Path(__file__).resolve().parent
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
