import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from PIL import Image
from skin_project.pipeline import prepare, verify, build_model, metrics, Lesions, train, main, validation_cutoff

class PipelineTests(unittest.TestCase):
    def test_split_frozen_patient_disjoint_and_reproducible(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frame = pd.DataFrame([dict(image_name=f'i{p}_{j}', patient_id=f'p{p}', target=p % 2)
                                  for p in range(100) for j in range(2)])
            frame.to_csv(root / 'input.csv', index=False)
            a = prepare(root / 'input.csv', root / 'a')
            b = prepare(root / 'input.csv', root / 'b')
            self.assertEqual(a, b)
            parts = [pd.read_csv(root / 'a' / f'{n}.csv') for n in ['train', 'val', 'test']]
            self.assertEqual(sum(map(len, parts)), len(frame))
            for i, part in enumerate(parts):
                for other in parts[i+1:]:
                    self.assertFalse(set(part.patient_id) & set(other.patient_id))
            verify(root / 'a')
            with (root / 'a/train.csv').open('a') as f:
                f.write('\n')
            with self.assertRaises(ValueError):
                verify(root / 'a')
            with self.assertRaises(FileExistsError):
                prepare(root / 'input.csv', root / 'a')
    def test_training_exports_validation_selected_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frame = pd.DataFrame([dict(image_name=f'i{p}', patient_id=f'p{p}', target=p % 2)
                                  for p in range(100)])
            frame.to_csv(root / 'input.csv', index=False)
            prepare(root / 'input.csv', root / 'splits')
            images = root / 'images'; images.mkdir()
            # Only train/validation images: training must not load test images.
            for name in ['train', 'val']:
                for row in pd.read_csv(root / 'splits' / f'{name}.csv').itertuples():
                    Image.new('RGB', (32,32), (row.target * 255, 90, 100)).save(images / f'{row.image_name}.jpg')
            args = argparse.Namespace(command='train', splits=str(root / 'splits'), images=str(images),
                out=str(root / 'run'), model='cnn', size=32, batch_size=20, epochs=1,
                patience=1, lr=.001, no_augment=True, unweighted=False)
            train(args)
            config = json.loads((root / 'run/config.json').read_text())
            self.assertEqual(config['seed'], 42)
            self.assertTrue(0 <= config['threshold'] <= 1)
            self.assertTrue((root / 'run/model.pt').is_file())
            self.assertEqual(len(pd.read_csv(root / 'run/validation_predictions.csv')),
                             len(pd.read_csv(root / 'splits/val.csv')))

            with patch('sys.argv', [
                'pipeline', 'train', '--model', 'cnn', '--epochs', '1',
                '--size', '32', '--batch-size', '20', '--lr', '.001',
                '--no-augment', '--splits', str(root / 'splits'),
                '--images', str(images), '--out', str(root / 'repeat'),
                '--seeds', '42', '43', '44',
            ]):
                main()

            configs = []
            for seed in (42, 43, 44):
                run = root / 'repeat' / f'repeat-seed-{seed}'
                current = json.loads((run / 'config.json').read_text())
                self.assertEqual(current['seed'], seed)
                self.assertEqual(current['split_sha256'], config['split_sha256'])
                self.assertEqual(Path(current['out']), run)
                self.assertTrue((run / 'model.pt').is_file())
                configs.append(current)
            self.assertEqual(len({row['model_sha256'] for row in configs}), 3)
            self.assertEqual(
                (root / 'repeat/repeat-seed-42/validation_predictions.csv').read_bytes(),
                (root / 'run/validation_predictions.csv').read_bytes(),
            )

    def test_missing_images_fail(self):
        with self.assertRaises(FileNotFoundError):
            Lesions(pd.DataFrame({'image_name':['absent']}), '/missing', 224)
    def test_metrics_counts(self):
        m = metrics(np.array([0,0,1,1]), np.array([.1,.8,.4,.9]), .5)
        self.assertEqual([m[k] for k in ['tn','fp','fn','tp']], [1,1,1,1])
        self.assertEqual(m['recall'], .5)
    def test_sensitivity_floor_uses_highest_feasible_cutoff_with_ties(self):
        targets = np.array([0, 1, 0, 1, 1])
        scores = np.array([.7, .9, .8, .7, .7])
        self.assertEqual(validation_cutoff(targets, scores, 2 / 3), .7)
        self.assertEqual(validation_cutoff(targets, scores, 1 / 3), .9)
        with self.assertRaises(ValueError):
            validation_cutoff(targets, scores, float('nan'))

    def test_model_shapes(self):
        for name in ['cnn','resnet18']:
            model = build_model(name).eval()
            with torch.no_grad():
                self.assertEqual(tuple(model(torch.zeros(2,3,224,224)).shape), (2,1))

if __name__ == '__main__':
    unittest.main()
