from pathlib import Path

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def preprocessing(training=False):
    from torchvision import transforms
    ops = [transforms.Resize((224, 224))]
    if training:
        ops += [transforms.RandomHorizontalFlip(), transforms.RandomRotation(15)]
    return transforms.Compose(ops + [transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


class ImageRows:
    def __init__(self, rows, images, training=False):
        self.rows = rows
        self.paths = [Path(images) / (r["image_name"] + ".jpg") for r in rows]
        missing = [p for p in self.paths if not p.is_file()]
        if missing:
            raise FileNotFoundError(str(len(missing)) + " images missing; first: " + str(missing[0]))
        self.transform = preprocessing(training)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        import torch
        from PIL import Image
        with Image.open(self.paths[index]) as image:
            x = self.transform(image.convert("RGB"))
        return x, torch.tensor(float(self.rows[index]["target"]), dtype=torch.float32)


def build_model(name, pretrained=True, head_only=True):
    from torch import nn
    if name == "cnn":
        return nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, 1))
    if name != "resnet18":
        raise ValueError("Unknown model: " + name)
    from torchvision.models import ResNet18_Weights, resnet18
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    if head_only:
        for parameter in model.parameters():
            parameter.requires_grad_(False)
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model


def set_training_mode(model, head_only=False):
    if head_only:
        # Keep frozen backbone BatchNorm buffers unchanged.
        model.eval()
        model.fc.train()
    else:
        model.train()
