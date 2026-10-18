import unittest
from train import smoke

class PrototypeTests(unittest.TestCase):
    def test_cnn_optimizes(self):
            result = smoke()
            self.assertFalse(result["research_result"])
            self.assertLess(result["final_loss"], result["initial_loss"] * 0.5)
            self.assertLessEqual(result["started_at"], result["finished_at"])
