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
            assert "No test performance is claimed yet" in path.read_text()
    config = json.loads((ROOT / "vercel.json").read_text())
    assert config["outputDirectory"] == "website"
    assert config["framework"] is None
    assert config["buildCommand"] == config["installCommand"] == ""
    assert (SITE / "404.html").is_file()
    print("Website references, model hooks, metadata, and Vercel configuration passed.")

if __name__ == "__main__":
    main()
