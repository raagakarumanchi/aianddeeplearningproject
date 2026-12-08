# Local demo checkpoints

The demo checks each checkpoint's SHA-256 against its evaluation metadata.
Package a checkpoint with `scripts/package_demo_weights.py --evaluation <evaluation-dir>`
and either `--cnn <model.pt>` or `--resnet18 <model.pt>`. Restart inference after
switching checkpoints. The original epoch-9 ResNet18 is also recognized through
its pinned hash when placed directly at `resnet18/model.pt`.
