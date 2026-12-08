#!/usr/bin/env python3
"""Check the static site's local references and integration contracts."""
import csv
from html import escape
import json
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "website"
API_ROUTES = {"/api/evaluation", "/api/predict"}

class Page(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.ids = set()
        self.refs = []
        self.models = set()
        self.description = False
        self.viewport = False
        self.lang = False
    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            assert attrs["id"] not in self.ids, "Duplicate id"
            self.ids.add(attrs["id"])
        self.lang |= tag == "html" and attrs.get("lang") == "en"
        self.description |= tag == "meta" and attrs.get("name") == "description"
        self.viewport |= tag == "meta" and attrs.get("name") == "viewport"
        if "data-model" in attrs:
            self.models.add(attrs["data-model"])
            assert attrs.get("aria-controls") == "model-detail"
            assert attrs.get("aria-pressed") in ("true", "false")
        for attr in ("src", "href"):
            if attr in attrs:
                self.refs.append(attrs[attr])

def cohort_rows():
    splits = ROOT / "results/splits"
    with (splits / "cnn-10epochs/evaluation/comparison.csv").open(newline="") as source:
        internal = {row["run"]: row for row in csv.DictReader(source)}
    with (splits / "isic-2019-external-evaluation/comparison.csv").open(newline="") as source:
        external = list(csv.DictReader(source))
    assert len(external) == len(internal)
    assert {row["run"] for row in external} == internal.keys()
    rows = []
    for outside in external:
        inside = internal[outside["run"]]
        assert float(inside["threshold"]) == float(outside["threshold"])
        cells = []
        for row in (inside, outside):
            detected, missed = int(row["tp"]), int(row["fn"])
            flagged, unflagged = int(row["fp"]), int(row["tn"])
            cells.extend([
                f'{float(row["roc_auc"]):.3f}',
                f'{detected:,} / {detected + missed:,}',
                f'{flagged:,} / {flagged + unflagged:,}',
            ])
        rows.append(
            f'<tr><th scope="row">{escape(outside["model"])}</th>'
            + "".join(f"<td>{cell}</td>" for cell in cells)
            + "</tr>"
        )
    return rows


def main():
    saved = json.loads((ROOT / "results/splits/evaluation/comparison.json").read_text())
    for path in SITE.glob("*.html"):
        page = Page()
        page.feed(path.read_text())
        assert page.lang and page.viewport, path.name
        for ref in page.refs:
            url = urlsplit(ref)
            if url.scheme or url.netloc:
                continue
            if not url.path:
                assert url.fragment in page.ids, ref
            elif url.path in API_ROUTES and path.name == "index.html":
                continue
            else:
                target = SITE / url.path.lstrip("/")
                if url.path == "/":
                    target = SITE / "index.html"
                assert target.is_file(), ref
        if path.name == "index.html":
            assert page.description
            assert "/api/evaluation" in page.refs
            assert page.models == {"cnn", "resnet18"}
            assert {"main", "try", "why", "gallery", "dataset", "method", "models", "results", "references", "model-name", "model-tag", "model-description", "model-detail"} <= page.ids
            text = path.read_text()
            assert 'data-results="baseline"' in text
            cohort_body = text.split("<!-- cohort rows -->", 1)[1].split("<!-- end cohort rows -->", 1)[0]
            assert [line.strip() for line in cohort_body.strip().splitlines()] == cohort_rows(), (
                "Website cohort comparison differs from saved evaluation CSVs"
            )
            assert "STAT UN3108" in text
            assert "not a diagnostic" in text.lower() or "Not a diagnostic" in text
            assert 'id="references"' in text
            assert "/assets/abcd-nci.jpg" in text
            assert "/assets/roc-pr-curves.png" in text
            for result in saved:
                assert format(result["roc_auc"], ".3f") in text
                assert format(result["average_precision"], ".3f") in text
    config = json.loads((ROOT / "vercel.json").read_text())
    # Torch makes the inference service exceed Vercel's function size limit, so
    # production currently ships web + evaluation only. Inference stays in-repo.
    assert set(config["services"]) == {"web", "evaluation"}
    assert config["rewrites"] == [{"source": "/(.*)", "destination": {"service": "web"}}]
    web = config["services"]["web"]
    evaluation = config["services"]["evaluation"]
    assert web["root"] == "website"
    assert evaluation["root"] == "services/evaluation"
    assert web["bindings"] == [
        {"type": "service", "service": "evaluation", "format": "url", "env": "EVALUATION_URL"},
    ]
    for service in config["services"].values():
        assert service["framework"] == "fastapi" and service["entrypoint"] == "main:app"
        assert (ROOT / service["root"] / "main.py").is_file()
        assert (ROOT / service["root"] / "requirements.txt").is_file()
    packaged = json.loads((ROOT / evaluation["root"] / "baseline.json").read_text())
    assert packaged == saved, "Evaluation service results differ from the frozen comparison."
    thresholds = json.loads((ROOT / "services/inference/thresholds.json").read_text())
    assert set(thresholds) == {"cnn", "resnet18"}
    assert (SITE / "404.html").is_file()
    print("Website references, model hooks, metadata, and Vercel configuration passed.")

if __name__ == "__main__":
    main()
