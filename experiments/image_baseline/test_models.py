import tempfile
import unittest
from pathlib import Path
import torch
from PIL import Image
from models import ImageRows, build_model, set_training_mode

class PrototypeTests(unittest.TestCase):
    def test_loader_and_missing_image(self):
            with tempfile.TemporaryDirectory() as d:
                rows = [{"image_name": "a", "patient_id": "p1", "target": "1"}]
                with self.assertRaises(FileNotFoundError):
                    ImageRows(rows, d)
                Image.new("L", (40, 50), color=128).save(Path(d) / "a.jpg")
                x, y = ImageRows(rows, d)[0]
                self.assertEqual(tuple(x.shape), (3, 224, 224))
                self.assertEqual(y.item(), 1.)
                self.assertTrue(torch.isfinite(x).all())

    def test_frozen_resnet_head_and_batchnorm(self):
            # Offline structural check: random weights, not a pretrained experiment.
            torch.manual_seed(7)
            torch.set_num_threads(1)
            model = build_model("resnet18", pretrained=False, head_only=True)
            self.assertTrue(all(not p.requires_grad for n, p in model.named_parameters()
                                if not n.startswith("fc.")))
            self.assertTrue(all(p.requires_grad for p in model.fc.parameters()))
            before = model.bn1.running_mean.clone()
            head = model.fc.weight.detach().clone()
            set_training_mode(model, head_only=True)
            optimizer = torch.optim.SGD(model.fc.parameters(), lr=0.01)
            prediction = model(torch.randn(2, 3, 64, 64)).flatten()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(prediction, torch.tensor([0., 1.]))
            loss.backward()
            optimizer.step()
            self.assertTrue(torch.equal(model.bn1.running_mean, before))
            self.assertFalse(torch.equal(model.fc.weight, head))

    def test_all_layer_fine_tuning(self):
            model = build_model("resnet18", pretrained=False, head_only=False)
            self.assertTrue(all(p.requires_grad for p in model.parameters()))
