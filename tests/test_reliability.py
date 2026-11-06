import argparse
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from skin_project.pipeline import atomic_output, build_model, metrics, validate_options, verify


class ReliabilityTests(unittest.TestCase):
    def test_failed_output_is_retryable_and_existing_output_is_protected(self):
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / 'run'
            args = argparse.Namespace(out=str(destination))

            @atomic_output
            def fails(options):
                Path(options.out).mkdir()
                (Path(options.out) / 'partial').write_text('incomplete')
                raise RuntimeError('interrupted')

            with self.assertRaises(RuntimeError):
                fails(args)
            self.assertFalse(destination.exists())
            self.assertEqual(list(Path(temporary).iterdir()), [])

            @atomic_output
            def succeeds(options):
                Path(options.out).mkdir()
                (Path(options.out) / 'config.json').write_text(json.dumps(vars(options)))

            succeeds(args)
            self.assertEqual(json.loads((destination / 'config.json').read_text())['out'], str(destination))
            self.assertEqual(args.out, str(destination))
            with self.assertRaises(FileExistsError):
                succeeds(args)

    def test_invalid_training_options(self):
        for options in [dict(epochs=0), dict(batch_size=-1), dict(patience=0),
                        dict(lr=float('nan')), dict(lr=0), dict(size=16)]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                validate_options(argparse.Namespace(**options))

    def test_invalid_predictions(self):
        for probabilities in [[float('nan'), .5], [-.1, .5], [.1, 1.1]]:
            with self.subTest(probabilities=probabilities), self.assertRaises(ValueError):
                metrics(np.array([0, 1]), np.array(probabilities), .5)
        with self.assertRaises(ValueError):
            metrics(np.array([0, 1]), np.array([.2, .8]), float('nan'))

    def test_incomplete_manifest_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            (Path(temporary) / 'manifest.json').write_text('{"splits": {}}')
            with self.assertRaises(ValueError):
                verify(temporary)

    def test_unknown_architecture_rejected(self):
        with self.assertRaises(ValueError):
            build_model('typo')
