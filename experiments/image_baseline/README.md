# Binary image prototype

A standalone starting point for binary image classification.

## Inspect metadata

Supply a CSV with image_name, patient_id, and target columns.
Labels must be 0 or 1. Image names must be unique filename stems.
Patient identifiers are required to check separation between partitions.

```sh
python experiments/image_baseline/metadata.py /path/to/metadata.csv
python -m unittest discover -s experiments/image_baseline -p test_metadata.py -v
```

The audit reports image counts, patient counts, and class balance.
It does not need images or machine-learning packages.
