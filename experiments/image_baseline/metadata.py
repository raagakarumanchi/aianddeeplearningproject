import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def read_metadata(path):
    with Path(path).open(newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"image_name", "patient_id", "target"}
        if not required <= set(reader.fieldnames or []):
            raise ValueError("CSV needs image_name, patient_id, and target columns.")
        rows = list(reader)
    seen = set()
    for row in rows:
        name = row["image_name"]
        if not name or name != Path(name).name or "/" in name or "\\" in name or name in {".", ".."}:
            raise ValueError("image_name must be a nonempty filename stem.")
        if name in seen:
            raise ValueError("Duplicate image_name: " + name)
        seen.add(name)
        row["patient_id"] = row["patient_id"].strip()
        if not row["patient_id"]:
            raise ValueError("Missing patient_id.")
        if row["target"] not in {"0", "1"}:
            raise ValueError("Targets must be binary 0/1 strings.")
    if not rows:
        raise ValueError("CSV is empty.")
    return rows


def summary(rows):
    labels = Counter(row["target"] for row in rows)
    return {"images": len(rows), "patients": len({r["patient_id"] for r in rows}),
            "negative": labels["0"], "positive": labels["1"],
            "positive_fraction": labels["1"] / len(rows)}


def validate_partitions(train, val):
    for label, rows in (("train", train), ("validation", val)):
        if {row["target"] for row in rows} != {"0", "1"}:
            raise ValueError(label + " must contain both classes.")
    if {r["patient_id"] for r in train} & {r["patient_id"] for r in val}:
        raise ValueError("Patient overlap between training and validation.")
    if {r["image_name"] for r in train} & {r["image_name"] for r in val}:
        raise ValueError("Image overlap between training and validation.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect binary-image metadata.")
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    print(json.dumps(summary(read_metadata(args.csv)), indent=2))
