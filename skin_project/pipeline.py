"""Reproducible SIIM-ISIC experiment. Run python -m skin_project.pipeline --help."""
import argparse
import hashlib
import json
import random
import math
import tempfile
from functools import wraps
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score,
                             precision_recall_curve, roc_curve)
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

SPLIT_SEED = 42
DEFAULT_TRAINING_SEED = 42

def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            checksum.update(chunk)
    return checksum.hexdigest()

def atomic_output(function):
    """Publish complete runs only; failed runs leave the destination retryable."""
    @wraps(function)
    def wrapped(args):
        destination = Path(args.out)
        if destination.exists():
            raise FileExistsError(f'Output already exists: {destination}')
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.pending-', dir=destination.parent) as temporary:
            staged = argparse.Namespace(**vars(args))
            staged.out = str(Path(temporary) / 'artifacts')
            result = function(staged)
            config_path = Path(staged.out) / 'config.json'
            if config_path.exists():
                config = json.loads(config_path.read_text())
                config['out'] = str(destination)
                config_path.write_text(json.dumps(config, indent=2))
            Path(staged.out).rename(destination)
        return result
    return wrapped


def validate_options(args):
    for name in ['batch_size', 'epochs', 'patience']:
        value = getattr(args, name, 1)
        if not isinstance(value, int) or value < 1:
            raise ValueError(f'{name} must be a positive integer')
    if getattr(args, 'size', 224) < 32:
        raise ValueError('Image size must be at least 32')
    lr = getattr(args, 'lr', 1e-4)
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError('Learning rate must be finite and positive')


def validate_predictions(y, p):
    if y.ndim != 1 or p.shape != y.shape or set(y) != {0, 1}:
        raise ValueError('Expected matching one-dimensional arrays with both target classes')
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('Predictions must be finite probabilities in [0, 1]')


def prepare(csv, out):
    """Split all metadata before image availability checks; never silently drop images."""
    out = Path(out)
    if out.exists():
        raise FileExistsError('Split directory exists. Reuse it; do not replace a frozen test set.')
    df = pd.read_csv(csv)
    if not {'image_name', 'patient_id', 'target'} <= set(df):
        raise ValueError('Required columns: image_name, patient_id, target')
    if df[['image_name', 'patient_id', 'target']].isna().any().any() or df.image_name.duplicated().any():
        raise ValueError('Missing IDs/labels or duplicate image IDs')
    if set(df.target) != {0, 1}:
        raise ValueError('Expected binary labels 0 and 1')
    if df.patient_id.nunique() < 10:
        raise ValueError('Need at least 10 patients for the fixed 10-fold protocol')
    # 10 grouped folds: 7 training, 1 validation, 2 test, approximately by images.
    folds = np.full(len(df), -1)
    splitter = StratifiedGroupKFold(10, shuffle=True, random_state=SPLIT_SEED)
    for fold, (_, ids) in enumerate(splitter.split(df, df.target, df.patient_id)):
        folds[ids] = fold
    parts = {'train': df[folds < 7], 'val': df[folds == 7], 'test': df[folds >= 8]}
    for name, part in parts.items():
        if set(part.target) != {0, 1}:
            raise ValueError(f'{name} lacks a class; revise protocol before training')
        for other, other_part in parts.items():
            if name != other and set(part.patient_id) & set(other_part.patient_id):
                raise ValueError('Patient leakage')
    out.mkdir(parents=True)
    summary = {'seed': SPLIT_SEED, 'source_sha256': digest(csv), 'splits': {}}
    for name, part in parts.items():
        path = out / f'{name}.csv'
        part.to_csv(path, index=False)
        summary['splits'][name] = {'images': len(part), 'patients': part.patient_id.nunique(),
                                  'positives': int(part.target.sum()), 'sha256': digest(path)}
    (out / 'manifest.json').write_text(json.dumps(summary, indent=2))
    return summary

def verify(splits):
    manifest = json.loads((Path(splits) / 'manifest.json').read_text())
    if set(manifest.get('splits', {})) != {'train', 'val', 'test'}:
        raise ValueError('Manifest must contain exactly train, val and test')
    for name, spec in manifest['splits'].items():
        if digest(Path(splits) / f'{name}.csv') != spec['sha256']:
            raise ValueError('Frozen split modified')
    return digest(Path(splits) / 'manifest.json')

def transform(size, augment=False):
    return transforms.Compose([transforms.Resize((size, size))] +
        ([transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
          transforms.RandomRotation(15)] if augment else []) +
        [transforms.ToTensor(), transforms.Normalize([.485, .456, .406], [.229, .224, .225])])

class Lesions(Dataset):
    def __init__(self, frame, images, size, augment=False, extension="jpg"):
        self.frame = frame.reset_index(drop=True)
        self.paths = [Path(images) / f'{x}.{extension}' for x in frame.image_name]
        missing = [str(x) for x in self.paths if not x.is_file()]
        if missing:
            raise FileNotFoundError(f'{len(missing)} missing images; first: {missing[0]}')
        self.transform = transform(size, augment)
    def __len__(self):
        return len(self.frame)
    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            tensor = self.transform(image.convert('RGB'))
        return tensor, torch.tensor(float(self.frame.iloc[index].target))

def build_model(name, pretrained=False):
    if name == 'cnn':
        return nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
            nn.Flatten(), nn.Dropout(.3), nn.Linear(64, 1))
    if name == 'resnet18':
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, 1)
        return model
    if name == 'efficientnet-b0':
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
        return model
    raise ValueError(f'Unknown model: {name}')

def loader(frame, args, train=False):
    return DataLoader(Lesions(frame, args.images, args.size, train and not args.no_augment,
                              getattr(args, 'image_extension', 'jpg')),
                      batch_size=args.batch_size, shuffle=train, num_workers=0,
                      generator=torch.Generator().manual_seed(getattr(args, 'seed', DEFAULT_TRAINING_SEED)))

def predict(model, batches, device):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for x, y in batches:
            ys.extend(y.tolist())
            ps.extend(model(x.to(device)).flatten().sigmoid().cpu().tolist())
    y, p = np.array(ys), np.array(ps)
    validate_predictions(y, p)
    return y, p

def metrics(y, p, threshold):
    validate_predictions(y, p)
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError('Threshold must be finite and in [0, 1]')
    pred = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(roc_auc=roc_auc_score(y, p), average_precision=average_precision_score(y, p),
                accuracy=accuracy_score(y, pred), precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0), specificity=float(tn / (tn + fp)),
                f1=f1_score(y, pred, zero_division=0), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))

def validation_cutoff(y, p, min_sensitivity=None):
    precision, recall, thresholds = precision_recall_curve(y, p)
    if min_sensitivity is not None:
        if not 0 < min_sensitivity <= 1:
            raise ValueError('Minimum validation sensitivity must be in (0, 1]')
        return float(thresholds[recall[:-1] >= min_sensitivity][-1])
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[np.argmax(f1)])


def select_ensemble_weights(targets, member_scores, min_sensitivity):
    """Select weights using validation false positives at a fixed sensitivity floor."""
    equal = np.full(3, 1 / 3)
    candidates = [equal]
    # Keep all three models in the ensemble and use a coarse grid on purpose.
    for first in range(1, 7):
        for second in range(1, 8 - first):
            candidates.append(np.array([first, second, 8 - first - second]) / 8)
    best_key = None
    for weights in candidates:
        scores = (np.mean(member_scores, axis=0) if weights is equal
                  else np.average(member_scores, weights=weights, axis=0))
        cutoff = validation_cutoff(targets, scores, min_sensitivity)
        false_positives = np.count_nonzero((targets == 0) & (scores >= cutoff))
        key = (false_positives, np.sum((weights - equal) ** 2))
        if best_key is None or key < best_key:
            best_key = key
            best = weights, cutoff, scores
    return best


def training_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')

@atomic_output
def train(args):
    validate_options(args)
    fingerprint = verify(args.splits)
    seed = getattr(args, 'seed', DEFAULT_TRAINING_SEED)
    validate_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = training_device()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError('Use a fresh run directory')
    frames = {k: pd.read_csv(Path(args.splits) / f'{k}.csv') for k in ['train', 'val']}
    batches = {k: loader(v, args, k == 'train') for k, v in frames.items()}
    model = build_model(args.model, args.model != 'cnn').to(device)
    labels = frames['train'].target
    weight = float((len(labels) - labels.sum()) / labels.sum()) if not args.unweighted else 1.0
    positive_weight = getattr(args, 'positive_weight', None)
    if positive_weight is not None:
        if args.unweighted or not math.isfinite(positive_weight) or positive_weight <= 0:
            raise ValueError('Positive weight must be finite, positive, and used without --unweighted')
        weight = positive_weight
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    out.mkdir(parents=True)
    checkpoint_metric = getattr(args, 'checkpoint_metric', 'val_auc')
    best, stale, history = -1., 0, []
    best_epoch = None
    print(f'Training {args.model} on {device} for up to {args.epochs} epochs', flush=True)
    for epoch in range(args.epochs):
        model.train(); loss_sum = 0.
        for step, (x, y) in enumerate(batches['train'], start=1):
            optimizer.zero_grad()
            loss = criterion(model(x.to(device)).flatten(), y.to(device))
            if not torch.isfinite(loss):
                raise ValueError('Non-finite training loss; check inputs and learning rate')
            loss.backward(); optimizer.step()
            loss_sum += loss.item() * len(y)
            if step % 100 == 0:
                print(f'{args.model} epoch {epoch + 1}: {step}/{len(batches["train"])} batches', flush=True)
        y, p = predict(model, batches['val'], device)
        epoch_metrics = dict(
            epoch=epoch + 1,
            loss=loss_sum / len(labels),
            val_auc=float(roc_auc_score(y, p)),
            val_average_precision=float(average_precision_score(y, p)),
        )
        history.append(epoch_metrics)
        print(epoch_metrics, flush=True)
        score = epoch_metrics[checkpoint_metric]
        if score > best:
            best, stale = score, 0
            best_epoch = epoch + 1
            # Copy tensors without moving parameters referenced by the optimizer.
            torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()},
                       out / 'model.pt')
        else:
            stale += 1
        if stale >= args.patience:
            break
    model.load_state_dict(torch.load(out / 'model.pt', map_location=device, weights_only=True))
    y, p = predict(model, batches['val'], device)
    threshold = validation_cutoff(y, p)
    config = vars(args).copy()
    config.update(
        device=str(device), split_sha256=fingerprint, threshold=threshold, seed=seed,
        checkpoint_metric=checkpoint_metric, best_epoch=best_epoch, positive_weight_used=weight,
        best_val_auc=max(row['val_auc'] for row in history),
        best_val_average_precision=max(row['val_average_precision'] for row in history),
        checkpoint_val_auc=float(roc_auc_score(y, p)),
        checkpoint_val_average_precision=float(average_precision_score(y, p)),
        model_sha256=digest(out / 'model.pt'),
    )
    (out / 'config.json').write_text(json.dumps(config, indent=2))
    (out / 'history.json').write_text(json.dumps(history, indent=2))
    predictions = frames['val'][['image_name', 'patient_id', 'target']].copy()
    predictions['probability'] = p
    predictions.to_csv(out / 'validation_predictions.csv', index=False)

SEED_SUMMARY_METRICS = ('roc_auc', 'average_precision', 'recall', 'specificity')


def validate_seed_comparison(configs):
    seeds = [config.get('seed') for config in configs]
    if len(seeds) != 3 or any(seed is None for seed in seeds) or len(set(seeds)) != 3:
        raise ValueError('Seed summaries require exactly three runs with distinct recorded seeds')
    recipe_fields = (
        'model', 'epochs', 'patience', 'lr', 'size', 'checkpoint_metric',
        'positive_weight_used', 'no_augment', 'batch_size', 'image_extension', 'device',
    )
    if any(len({config.get(field) for config in configs}) != 1 for field in recipe_fields):
        raise ValueError('Seed summaries require the same model, training settings, and device')
    return seeds


def load_evaluation_model(run, config, device):
    model = build_model(config['model'])
    model.load_state_dict(torch.load(Path(run) / 'model.pt', map_location='cpu', weights_only=True))
    return model.to(device)


def export_test_predictions(frame, y, scores, threshold, name, out, axes):
    predictions = frame.copy()
    predictions['probability'] = scores
    predictions['prediction'] = (scores >= threshold).astype(int)
    predictions['error'] = predictions.prediction != predictions.target
    predictions.to_csv(out / f'{name}_predictions.csv', index=False)
    errors = predictions[predictions.error].copy()
    errors['confidence'] = (errors.probability - threshold).abs()
    errors.sort_values('confidence', ascending=False).to_csv(out / f'{name}_errors.csv', index=False)
    fpr, tpr, _ = roc_curve(y, scores)
    axes[0].plot(fpr, tpr, label=name)
    precision, recall, _ = precision_recall_curve(y, scores)
    axes[1].plot(recall, precision, label=name)


@atomic_output
def evaluate(args):
    validate_options(args)
    fingerprint = verify(args.splits)
    if not args.runs:
        raise ValueError('Provide at least one run directory')
    configs = [json.loads((Path(run) / 'config.json').read_text()) for run in args.runs]
    summarize_seeds = getattr(args, 'summarize_seeds', False)
    ensemble = getattr(args, 'ensemble', False)
    min_sensitivity = getattr(args, 'ensemble_min_sensitivity', None)
    optimize = getattr(args, 'optimize_ensemble', False)
    if optimize and (not ensemble or min_sensitivity is None):
        raise ValueError('--optimize-ensemble requires --ensemble and --ensemble-min-sensitivity')
    if min_sensitivity is not None and (not ensemble or not 0 < min_sensitivity <= 1):
        raise ValueError('--ensemble-min-sensitivity requires --ensemble and a value in (0, 1]')
    seeds = validate_seed_comparison(configs) if summarize_seeds or ensemble else []
    for run, c in zip(args.runs, configs):
        if c['split_sha256'] != fingerprint or digest(Path(run) / 'model.pt') != c['model_sha256']:
            raise ValueError('Mismatched split or checkpoint')
    run_names = [Path(run).name for run in args.runs]
    if len(set(run_names)) != len(run_names):
        raise ValueError('Run directory names must be unique')
    ensemble_name = 'seed-ensemble'
    weighted_name = 'weighted-seed-ensemble'
    if optimize and weighted_name in run_names:
        raise ValueError(f'{weighted_name} is reserved for weighted ensemble outputs')
    if ensemble and ensemble_name in run_names:
        raise ValueError(f'{ensemble_name} is reserved for ensemble outputs')
    if len({c['size'] for c in configs}) != 1:
        raise ValueError('Models must use the same image size')
    out = Path(args.out)
    if out.exists():
        raise FileExistsError('Final evaluation already exists. Do not tune on test results.')
    frame = pd.read_csv(Path(args.splits) / 'test.csv')
    out.mkdir(parents=True)
    results = []
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    device = training_device()
    args.size = configs[0]['size']
    args.no_augment = True
    if ensemble:
        validation = pd.read_csv(Path(args.splits) / 'val.csv')
        validation_batches = loader(validation, args)
        validation_scores = [
            predict(load_evaluation_model(run, config, device), validation_batches, device)[1]
            for run, config in zip(args.runs, configs)
        ]
        val_targets = validation.target.to_numpy()
        val_scores = np.mean(validation_scores, axis=0)
        ensemble_threshold = validation_cutoff(val_targets, val_scores)
        if min_sensitivity is not None:
            sensitivity_threshold = validation_cutoff(val_targets, val_scores, min_sensitivity)
            member_thresholds = [
                validation_cutoff(val_targets, scores, min_sensitivity)
                for scores in validation_scores
            ]
        if optimize:
            weights, weighted_threshold, weighted_validation_scores = select_ensemble_weights(
                val_targets, validation_scores, min_sensitivity
            )
    test_scores = []
    test_batches = loader(frame, args)
    for run, c, name in zip(args.runs, configs, run_names):
        model = load_evaluation_model(run, c, device)
        y, p = predict(model, test_batches, device)
        if ensemble:
            test_scores.append(p)
        history = pd.read_json(Path(run) / 'history.json')
        training_fig, training_axes = plt.subplots(1, 2, figsize=(9, 3))
        training_axes[0].plot(history.epoch, history.loss)
        training_axes[0].set(title='Training loss', xlabel='Epoch')
        training_axes[1].plot(history.epoch, history.val_auc)
        training_axes[1].set(title='Validation ROC-AUC', xlabel='Epoch')
        training_fig.tight_layout(); training_fig.savefig(out / f'{name}_training.png'); plt.close(training_fig)
        results.append(dict(run=name, model=c['model'], threshold=c['threshold'], **metrics(y, p, c['threshold'])))
        export_test_predictions(frame, y, p, c['threshold'], name, out, axes)
    if ensemble:
        scores = np.mean(test_scores, axis=0)
        results.append(dict(run=ensemble_name, model=configs[0]['model'],
                            threshold=ensemble_threshold, **metrics(y, scores, ensemble_threshold)))
        export_test_predictions(frame, y, scores, ensemble_threshold, ensemble_name, out, axes)
    if optimize:
        weighted_scores = scores if np.all(weights == weights[0]) else np.average(test_scores, weights=weights, axis=0)
        weighted_test = metrics(y, weighted_scores, weighted_threshold)
        results.append(dict(run=weighted_name, model=configs[0]['model'],
                            threshold=weighted_threshold, **weighted_test))
        export_test_predictions(frame, y, weighted_scores, weighted_threshold, weighted_name, out, axes)
    for ax, title, xlabel, ylabel in zip(axes, ['ROC', 'Precision–recall'], ['False positive rate', 'Recall'], ['Recall', 'Precision']):
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel); ax.legend()
    fig.tight_layout(); fig.savefig(out / 'curves.png'); plt.close(fig)
    pd.DataFrame(results).to_csv(out / 'comparison.csv', index=False)
    (out / 'comparison.json').write_text(json.dumps(results, indent=2))
    checkpoint_metadata = {
        name: {
            'model': row['model'], 'model_sha256': config['model_sha256'],
            'size': config['size'], 'threshold': row['threshold'],
            'roc_auc': row['roc_auc'], 'average_precision': row['average_precision'],
        }
        for name, config, row in zip(run_names, configs, results)
    }
    (out / 'checkpoint_metadata.json').write_text(json.dumps(checkpoint_metadata, indent=2))
    report = ['# Held-out test evaluation', '',
              f'Test images: {len(frame)}; melanoma cases: {int(frame.target.sum())}.',
              f'Always-negative accuracy: {1 - frame.target.mean():.4f}; recall: 0.',
              f'Split manifest SHA256: {fingerprint}', '',
              'Thresholds and checkpoints were selected using validation data.', '']
    for row in results:
        report += [f"## {row['run']}", '',
                   *[f'- {key}: {value}' for key, value in row.items()], '']
    if ensemble:
        report += [
            '## Ensemble method', '',
            f'Equal-weight mean of sigmoid scores from {", ".join(run_names)}.',
            'Its own cutoff maximizes F1 on averaged validation scores.', '',
        ]
        if min_sensitivity is not None:
            thresholds = {
                'Validation F1': ensemble_threshold,
                'Validation sensitivity floor': sensitivity_threshold,
            }
            operating_points = [
                dict(policy=policy, threshold=threshold,
                     validation=metrics(val_targets, val_scores, threshold),
                     test=metrics(y, scores, threshold))
                for policy, threshold in thresholds.items()
            ]
            matched = [
                dict(run=name, threshold=threshold,
                     validation=metrics(val_targets, member_val, threshold),
                     test=metrics(y, member_test, threshold))
                for name, threshold, member_val, member_test in zip(
                    run_names, member_thresholds, validation_scores, test_scores
                )
            ]
            constrained = operating_points[1]
            matched.append(dict(run=ensemble_name, threshold=sensitivity_threshold,
                                validation=constrained['validation'], test=constrained['test']))
            if optimize:
                match = dict(run=weighted_name, threshold=weighted_threshold,
                             weights=dict(zip(run_names, weights.tolist())),
                             validation=metrics(val_targets, weighted_validation_scores, weighted_threshold),
                             test=weighted_test)
                matched.append(match)
                report += [
                    'The weighted ensemble minimizes validation false positives on a fixed grid '
                    'at the same sensitivity floor. Ties favor weights closest to equal.',
                    f"Weights by run: {match['weights']}.", '',
                ]
            comparison = dict(min_validation_sensitivity=min_sensitivity,
                              operating_points=operating_points, matched_sensitivity=matched)
            (out / 'ensemble_cutoffs.json').write_text(json.dumps(comparison, indent=2))
            report += [
                '### False positives at two validation-selected cutoffs', '',
                f'The alternative takes the highest cutoff with validation sensitivity of at least {min_sensitivity:.1%}.',
                'The sensitivity floor applies to validation. Held-out sensitivity can differ.', '',
                '| Policy | Cutoff | Validation sensitivity | Test false positives | Test missed melanomas | Test sensitivity |',
                '| --- | ---: | ---: | ---: | ---: | ---: |',
            ]
            for point in operating_points:
                val, test = point['validation'], point['test']
                report.append(
                    f"| {point['policy']} | {point['threshold']:.6g} | {val['recall']:.1%} "
                    f"| {test['fp']} | {test['fn']} | {test['recall']:.1%} |"
                )
            report += [
                '', '### Ensemble and members at the same validation sensitivity floor', '',
                '| Run | Validation sensitivity | Test false positives | Test missed melanomas | Test sensitivity |',
                '| --- | ---: | ---: | ---: | ---: |',
            ]
            for point in matched:
                val, test = point['validation'], point['test']
                report.append(f"| {point['run']} | {val['recall']:.1%} | {test['fp']} | {test['fn']} | {test['recall']:.1%} |")
            report.append('')

    if summarize_seeds:
        per_seed = pd.DataFrame(results[:len(seeds)]).loc[:, list(SEED_SUMMARY_METRICS)]
        per_seed.insert(0, 'seed', seeds)
        per_seed.to_csv(out / 'per_seed.csv', index=False)
        summary = per_seed.loc[:, list(SEED_SUMMARY_METRICS)].agg(['mean', 'std']).T
        summary.to_csv(out / 'seed_summary.csv', index_label='metric')
        report += ['## Variation across training seeds', '',
                   f'Seeds: {", ".join(map(str, seeds))}.',
                   'Sample standard deviations use the same held-out patients for every seed.', '',
                   '| Metric | Mean | Sample SD |', '| --- | ---: | ---: |']
        for metric, row in summary.iterrows():
            report.append(f"| {metric} | {row['mean']:.4f} | {row['std']:.4f} |")
        report.append('')
    report += ['## Interpretation limits', '',
               'Results on one split do not establish statistical superiority. Review exported errors and source images before drawing conclusions. Scores are uncalibrated; this is educational research, not clinical validation.']
    (out / 'report.md').write_text('\n'.join(report))

def validate_seed(seed):
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('Training seed must be an integer in [0, 4294967295]')


def train_seeds(args, seeds):
    for seed in seeds:
        validate_seed(seed)
    if len(seeds) != 3 or len(set(seeds)) != 3:
        raise ValueError('Provide three distinct training seeds')
    root = Path(args.out)
    runs = [root / f'{root.name}-seed-{seed}' for seed in seeds]
    for run in runs:
        if run.exists():
            raise FileExistsError(f'Output already exists: {run}')
    for seed, run in zip(seeds, runs):
        options = vars(args).copy()
        options.update(seed=seed, out=str(run))
        train(argparse.Namespace(**options))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare'); prep.add_argument('--csv', default='data/train.csv'); prep.add_argument('--out', default='results/splits')
    training = sub.add_parser('train')
    training.add_argument('--model', choices=['cnn', 'resnet18', 'efficientnet-b0'], required=True)
    training.add_argument('--epochs', type=int, default=2); training.add_argument('--patience', type=int, default=5)
    training.add_argument('--lr', type=float, default=1e-4); training.add_argument('--size', type=int, default=224)
    training.add_argument('--checkpoint-metric',
                          choices=['val_auc', 'val_average_precision'], default='val_auc')
    weighting = training.add_mutually_exclusive_group()
    weighting.add_argument('--unweighted', action='store_true')
    weighting.add_argument('--positive-weight', type=float)
    training.add_argument('--no-augment', action='store_true')
    seeding = training.add_mutually_exclusive_group()
    seeding.add_argument('--seed', type=int, default=DEFAULT_TRAINING_SEED,
                         help='Training seed for a single run (default: %(default)s)')
    seeding.add_argument('--seeds', nargs=3, type=int, metavar='SEED',
                         help='Train three runs with distinct seeds under --out')
    evaluation = sub.add_parser('evaluate')
    evaluation.add_argument('--runs', nargs='+', required=True)
    evaluation.add_argument('--ensemble', action='store_true',
                            help='Evaluate the equal-weight ensemble of three runs')
    evaluation.add_argument('--ensemble-min-sensitivity', type=float,
                            help='Compare the F1 cutoff with the highest cutoff meeting this validation sensitivity')
    evaluation.add_argument('--optimize-ensemble', action='store_true',
                            help='Tune positive ensemble weights on validation at the sensitivity floor')
    evaluation.add_argument('--summarize-seeds', action='store_true',
                            help='Report per-seed values, means, and sample standard deviations')
    for p in [training, evaluation]:
        p.add_argument('--splits', default='results/splits'); p.add_argument('--images', default='data/jpeg/train')
        p.add_argument('--image-extension', choices=['jpg', 'png'], default='jpg')
        p.add_argument('--batch-size', type=int, default=32); p.add_argument('--out', required=True)
    args = parser.parse_args()
    if args.command == 'prepare':
        print(json.dumps(prepare(args.csv, args.out), indent=2))
    elif args.command == 'train':
        seeds = args.seeds
        del args.seeds
        if seeds is None:
            train(args)
        else:
            train_seeds(args, seeds)
    else:
        evaluate(args)

if __name__ == '__main__':
    main()
