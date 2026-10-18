import hashlib
import json
from datetime import datetime, timezone
from metadata import read_metadata, summary, validate_partitions
from models import ImageRows, build_model, set_training_mode


def now():
    return datetime.now(timezone.utc).isoformat()


def fit(args):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader
    started = now()
    torch.manual_seed(args.seed)
    train = read_metadata(args.train_csv)
    val = read_metadata(args.val_csv)
    validate_partitions(train, val)
    training = ImageRows(train, args.images, training=True)
    validation = ImageRows(val, args.images)
    if args.out.exists():
        raise FileExistsError("Output already exists: " + str(args.out))
    head_only = args.model == "resnet18" and not args.fine_tune
    model = build_model(args.model, pretrained=True, head_only=head_only)
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr)
    criterion = nn.BCEWithLogitsLoss()
    loaders = (
        DataLoader(training, batch_size=args.batch_size, shuffle=True,
                   generator=torch.Generator().manual_seed(args.seed)),
        DataLoader(validation, batch_size=args.batch_size))
    history = []
    for epoch in range(args.epochs):
        set_training_mode(model, head_only)
        total = 0.
        for x, y in loaders[0]:
            optimizer.zero_grad()
            loss = criterion(model(x).flatten(), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
        model.eval()
        val_loss = 0.
        with torch.no_grad():
            for x, y in loaders[1]:
                val_loss += criterion(model(x).flatten(), y).item() * len(y)
        history.append({"epoch": epoch + 1, "train_loss": total / len(training),
                        "validation_loss": val_loss / len(validation)})
    report = {"kind": "prototype_training", "started_at": started, "finished_at": now(),
              "model": args.model, "imagenet_pretrained": args.model == "resnet18",
              "head_only": head_only, "seed": args.seed, "learning_rate": args.lr,
              "batch_size": args.batch_size, "image_size": 224,
              "train": summary(train), "validation": summary(val), "history": history,
              "torch_version": str(torch.__version__),
              "metadata_sha256": {key: hashlib.sha256(path.read_bytes()).hexdigest()
                                  for key, path in (("train", args.train_csv), ("validation", args.val_csv))}}
    args.out.mkdir(parents=True, exist_ok=False)
    torch.save(model.state_dict(), args.out / "last_weights.pt")
    (args.out / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
