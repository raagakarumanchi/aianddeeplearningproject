#!/usr/bin/env python3
"""Copy trained checkpoints into the course-demo inference service."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "services/inference/weights"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cnn", type=Path, help="Path to CNN model.pt")
    parser.add_argument("--resnet18", type=Path, help="Path to ResNet18 model.pt")
    parser.add_argument("--evaluation", type=Path, help="Evaluation directory with checkpoint_metadata.json")
    parser.add_argument(
        "--calibration-summary",
        type=Path,
        help="Optional calibration_summary.json to attach validation-fitted Platt parameters",
    )
    args = parser.parse_args()
    if not args.cnn and not args.resnet18:
        raise SystemExit("Provide --cnn and/or --resnet18 paths to model.pt")

    if args.evaluation:
        metadata_by_run = json.loads((args.evaluation / "checkpoint_metadata.json").read_text())
    else:
        metadata_by_run = json.loads((DEST.parent / "thresholds.json").read_text())

    mapping = {"cnn": args.cnn, "resnet18": args.resnet18}
    for name, source in mapping.items():
        if source is None:
            continue
        if not source.is_file():
            raise SystemExit(f"Missing checkpoint: {source}")
        checkpoint = source.read_bytes()
        digest = hashlib.sha256(checkpoint).hexdigest()
        matches = [
            metadata for metadata in metadata_by_run.values()
            if metadata.get("model") == name and metadata.get("model_sha256") == digest
        ]
        if not matches:
            raise SystemExit(f"No matching evaluation metadata for {source}. Pass --evaluation for that checkpoint.")
        metadata = dict(matches[0])
        if args.calibration_summary:
            cal = json.loads(args.calibration_summary.read_text())
            platt = cal.get("calibrator_parameters", {}).get("platt")
            if isinstance(platt, dict) and "slope" in platt and "intercept" in platt:
                metadata["platt"] = {
                    "slope": float(platt["slope"]),
                    "intercept": float(platt["intercept"]),
                }
        target = DEST / name / "model.pt"
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
            staged = Path(temporary)
            (staged / "model.pt").write_bytes(checkpoint)
            (staged / "checkpoint.json").write_text(json.dumps(metadata, indent=2))
            (staged / "model.pt").replace(target)
            (staged / "checkpoint.json").replace(target.with_name("checkpoint.json"))
        print(f"Packaged {name} -> {target}")


if __name__ == "__main__":
    main()
