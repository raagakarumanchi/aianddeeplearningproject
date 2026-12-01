#!/usr/bin/env python3
"""Check the static site's local references and integration contracts."""
import json
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "website"

class Page(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.ids = set()
        self.refs = []
        self.models = set()
        self.metrics = {}
        self.metric = None
        self.cell = None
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
        if tag == "tr":
            self.metric = attrs.get("data-metric")
            if self.metric is not None:
                assert self.metric not in self.metrics, f"Duplicate metric: {self.metric}"
                self.metrics[self.metric] = []
        if tag == "td" and self.metric is not None:
            self.cell = []
        for attr in ("src", "href"):
            if attr in attrs:
                self.refs.append(attrs[attr])

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag == "td" and self.cell is not None:
            self.metrics[self.metric].append("".join(self.cell).strip())
            self.cell = None
        if tag == "tr":
            self.metric = None


def check_baseline(page):
    saved = json.loads((ROOT / "results/splits/evaluation/comparison.json").read_text())
    models = {result["model"]: result for result in saved}
    expected = {key: [] for key in ("roc_auc", "average_precision", "tp", "fn", "fp", "precision", "recall")}
    for name in ("cnn", "resnet18"):
        result = models[name]
        expected["roc_auc"].append(f"{result['roc_auc']:.3f}")
        expected["average_precision"].append(f"{result['average_precision']:.3f}")
        expected["tp"].append(f"{result['tp']:,} of {result['tp'] + result['fn']:,}")
        expected["fn"].append(f"{result['fn']:,}")
        expected["fp"].append(f"{result['fp']:,}")
        expected["precision"].append(f"{result['precision']:.1%}")
        expected["recall"].append(f"{result['recall']:.1%}")
    assert page.metrics == expected, "Website metrics differ from the saved evaluation"


def main():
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
            else:
                target = SITE / url.path.lstrip("/")
                if url.path == "/":
                    target = SITE / "index.html"
                assert target.is_file(), ref
        if path.name == "index.html":
            assert page.description
            assert page.models == {"cnn", "resnet18"}
            assert {"main", "method", "models", "results", "model-name", "model-tag", "model-description", "model-detail"} <= page.ids
            text = path.read_text()
            assert 'data-results="baseline"' in text
            check_baseline(page)
    config = json.loads((ROOT / "vercel.json").read_text())
    assert config["outputDirectory"] == "website"
    assert config["framework"] is None
    assert config["buildCommand"] == config["installCommand"] == ""
    assert (SITE / "404.html").is_file()
    print("Website references, model hooks, metadata, and Vercel configuration passed.")

if __name__ == "__main__":
    main()
