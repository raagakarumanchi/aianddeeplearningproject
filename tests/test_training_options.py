import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import torch
from PIL import Image

from skin_project.pipeline import Lesions, prepare, train, training_device


class TrainingOptionTests(unittest.TestCase):
    def test_device_preference(self):
        for cuda, mps, expected in [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")]:
            with self.subTest(expected=expected), \
                 patch("torch.cuda.is_available", return_value=cuda), \
                 patch("torch.backends.mps.is_available", return_value=mps):
                self.assertEqual(training_device().type, expected)

    def test_png_images_are_loaded_without_jpeg_files(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            Image.new("RGB", (32, 32), (100, 60, 30)).save(root / "sample.png")
            frame = pd.DataFrame([{"image_name": "sample", "target": 1}])
            x, y = Lesions(frame, root, 32, extension="png")[0]
            self.assertEqual(tuple(x.shape), (3, 32, 32))
            self.assertEqual(float(y), 1.)
            with self.assertRaises(FileNotFoundError):
                Lesions(frame, root, 32)

    def test_average_precision_selects_checkpoint_independently_of_auc(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            frame = pd.DataFrame([dict(image_name=f"i{p}", patient_id=f"p{p}", target=p % 2)
                                  for p in range(100)])
            frame.to_csv(root / "metadata.csv", index=False)
            prepare(root / "metadata.csv", root / "splits")
            images = root / "images"
            images.mkdir()
            for part in ("train", "val"):
                for row in pd.read_csv(root / "splits" / f"{part}.csv").itertuples():
                    Image.new("RGB", (32, 32), (row.target * 200, 80, 40)).save(images / f"{row.image_name}.png")
            args = argparse.Namespace(
                command="train", model="cnn", splits=str(root / "splits"),
                images=str(images), image_extension="png", size=32, batch_size=20,
                epochs=2, patience=2, lr=.001, no_augment=True, unweighted=False,
                checkpoint_metric="val_average_precision", out=str(root / "run"))
            # Controlled scores deliberately favor different epochs.
            with patch("skin_project.pipeline.roc_auc_score", side_effect=[.9, .95, .9]), \
                 patch("skin_project.pipeline.average_precision_score", side_effect=[.8, .7, .8]), \
                 patch("skin_project.pipeline.training_device", return_value=torch.device("cpu")):
                train(args)
            config = json.loads((root / "run/config.json").read_text())
            self.assertEqual(config["checkpoint_metric"], "val_average_precision")
            self.assertEqual(config["best_epoch"], 1)
            self.assertAlmostEqual(config["best_val_auc"], .95)
            self.assertAlmostEqual(config["checkpoint_val_auc"], .9)
            self.assertAlmostEqual(config["checkpoint_val_average_precision"], .8)
            self.assertEqual(config["image_extension"], "png")
            self.assertTrue((root / "run/model.pt").is_file())


if __name__ == "__main__":
    unittest.main()
