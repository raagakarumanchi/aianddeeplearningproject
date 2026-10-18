import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import torch
from PIL import Image
from training import fit

class PrototypeTests(unittest.TestCase):
    def test_training_writes_weights_and_actual_run_metadata(self):
            torch.set_num_threads(1)
            with tempfile.TemporaryDirectory() as d:
                root = Path(d)
                for partition in ("train", "val"):
                    rows = ["image_name,patient_id,target"]
                    for i in range(4):
                        name = partition + str(i)
                        Image.new("RGB", (32, 32), color=(20 + i * 40,) * 3).save(root / (name + ".jpg"))
                        rows.append(name + "," + name + "," + str(i % 2))
                    (root / (partition + ".csv")).write_text("\n".join(rows) + "\n")
                args = SimpleNamespace(train_csv=root / "train.csv", val_csv=root / "val.csv",
                                       images=root, model="cnn", fine_tune=False, seed=7,
                                       lr=0.001, batch_size=2, epochs=1, out=root / "run")
                with contextlib.redirect_stdout(io.StringIO()):
                    fit(args)
                report = json.loads((args.out / "run.json").read_text())
                self.assertTrue((args.out / "last_weights.pt").is_file())
                self.assertEqual(len(report["history"]), 1)
                self.assertEqual(report["train"]["images"], 4)
                self.assertLessEqual(report["started_at"], report["finished_at"])
                self.assertEqual(len(report["metadata_sha256"]["train"]), 64)
                with self.assertRaises(FileExistsError):
                    fit(args)
