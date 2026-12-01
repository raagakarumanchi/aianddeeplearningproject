#!/usr/bin/env python3
"""Copy trained checkpoints into the course-demo inference service."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "services/inference/weights"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cnn", type=Path, help="Path to CNN model.pt")
    parser.add_argument("--resnet18", type=Path, help="Path to ResNet18 model.pt")
    args = parser.parse_args()
    if not args.cnn and not args.resnet18:
        raise SystemExit("Provide --cnn and/or --resnet18 paths to model.pt")

    mapping = {"cnn": args.cnn, "resnet18": args.resnet18}
    for name, source in mapping.items():
        if source is None:
            continue
        if not source.is_file():
            raise SystemExit(f"Missing checkpoint: {source}")
        target = DEST / name / "model.pt"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        print(f"Packaged {name} -> {target}")


if __name__ == "__main__":
    main()
