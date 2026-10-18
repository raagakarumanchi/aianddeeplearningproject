# Binary image training prototype

A self-contained exploration of image loading, a small CNN, and transfer learning.
It does not import the main project's pipeline or require its data directory.

## Setup and software check

Use Python 3.11 in a fresh virtual environment:

```sh
python3 -m venv .venv-prototype
source .venv-prototype/bin/activate
pip install -r experiments/image_baseline/requirements.txt
python -m unittest discover -s experiments/image_baseline -p 'test_*.py' -v
python experiments/image_baseline/train.py smoke
```

The smoke command actually optimizes a CNN on artificial color patches. Its loss
must decrease, but it says nothing about skin-lesion performance. JSON output uses
the actual execution time. No pretrained weights or image downloads are required.

## Metadata inspection

Supply your own CSV with `image_name,patient_id,target` columns. Targets must be
0 or 1, image names must be unique filename stems, and patient IDs cannot be blank.

```sh
python experiments/image_baseline/train.py audit --csv /path/to/metadata.csv
```

This reports image/patient counts and class balance using only the standard library.
It does not generate a split. Prepare separate training and validation CSVs before
training; their patients and images must not overlap, and both classes must occur
in both partitions. Reuse those same partitions for model comparisons. Keep any
test set separate and unused during prototyping.

## Small training experiments

Supply actual images as `/path/to/images/<image_name>.jpg`. Missing files are errors.
The loader resizes RGB images to 224 × 224 and uses ImageNet normalization.
Only training images receive horizontal flips and small rotations.

```sh
python experiments/image_baseline/train.py train \
  --train-csv /path/to/train.csv --val-csv /path/to/validation.csv \
  --images /path/to/images --model cnn --epochs 3 \
  --out experiments/image_baseline/_runs/cnn
python experiments/image_baseline/train.py train \
  --train-csv /path/to/train.csv --val-csv /path/to/validation.csv \
  --images /path/to/images --model resnet18 --epochs 3 \
  --out experiments/image_baseline/_runs/resnet-head
```

ResNet18 loads ImageNet weights and trains a new binary classification head.
The first run downloads the weights. Its frozen backbone stays in evaluation
mode so BatchNorm statistics remain fixed. Add `--fine-tune --lr 0.0001` for a
separate experiment that updates every layer. This uses pretraining performed
elsewhere; it does not pretrain ResNet18.

Training runs on CPU, saves last-epoch weights and per-epoch train/validation
loss, records metadata hashes and actual run times, and refuses existing output
directories. This deliberately small prototype has no early stopping,
class weighting, threshold tuning, test evaluation, or performance claims.

References:
- https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html
- https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html
