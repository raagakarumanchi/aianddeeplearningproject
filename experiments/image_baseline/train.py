"""Run independent binary-image training experiments."""
import argparse
import json
from pathlib import Path
from metadata import read_metadata, summary
from models import build_model
from training import fit, now


def smoke(steps=30, seed=7):
    """Overfit artificial color patches. This is a software check, not research evidence."""
    import torch
    from torch import nn
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    started = now()
    y = torch.tensor([0., 1.] * 8)
    x = torch.randn(16, 3, 32, 32) * 0.05 + y[:, None, None, None] * 0.8
    model = build_model("cnn")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.BCEWithLogitsLoss()
    model.train()
    with torch.no_grad():
        initial = criterion(model(x).flatten(), y).item()
    losses = []
    for _ in range(steps):
        optimizer.zero_grad()
        loss = criterion(model(x).flatten(), y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    model.eval()
    with torch.no_grad():
        final = criterion(model(x).flatten(), y).item()
    if not final < initial * 0.5:
        raise RuntimeError("CNN sanity check did not reduce loss sufficiently.")
    return {"kind": "synthetic_optimization_check", "research_result": False,
            "started_at": started, "finished_at": now(), "seed": seed,
            "steps": steps, "initial_loss": initial, "final_loss": final,
            "training_losses": losses, "torch_version": str(torch.__version__)}


def positive_int(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("Must be at least 1.")
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser("audit", help="Inspect metadata without loading torch or images.")
    audit.add_argument("--csv", type=Path, required=True)
    sanity = commands.add_parser("smoke", help="Run a synthetic CNN optimization check.")
    sanity.add_argument("--steps", type=positive_int, default=30)
    train = commands.add_parser("train", help="Train using explicit patient-disjoint CSVs.")
    train.add_argument("--train-csv", type=Path, required=True)
    train.add_argument("--val-csv", type=Path, required=True)
    train.add_argument("--images", type=Path, required=True)
    train.add_argument("--model", choices=["cnn", "resnet18"], default="cnn")
    train.add_argument("--fine-tune", action="store_true", help="Train all ResNet18 layers.")
    train.add_argument("--epochs", type=positive_int, default=3)
    train.add_argument("--batch-size", type=positive_int, default=16)
    train.add_argument("--lr", type=float, default=0.001)
    train.add_argument("--seed", type=int, default=7)
    train.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "audit":
        print(json.dumps(summary(read_metadata(args.csv)), indent=2))
    elif args.command == "smoke":
        print(json.dumps(smoke(args.steps), indent=2))
    else:
        if args.lr <= 0:
            parser.error("--lr must be positive.")
        fit(args)


if __name__ == "__main__":
    main()
