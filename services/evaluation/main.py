"""Serve the frozen, aggregate baseline from the research repository."""

import json
from pathlib import Path

from fastapi import FastAPI

BASELINE = json.loads(Path(__file__).with_name("baseline.json").read_text(encoding="utf-8"))
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)


@app.get("/baseline")
def baseline():
    return BASELINE
