import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("quality", Path(__file__).resolve().parents[1] / "scripts/evaluate_reserved_quality.py")
quality = importlib.util.module_from_spec(spec)
spec.loader.exec_module(quality)

def row(i, compact=0, reference=0):
    return dict(image_id=i, label=0, predictions=dict(compact=compact, resnet18=reference, grid_fixed=reference))

class ReservedQualityTests(unittest.TestCase):
    def test_duplicate_rejected(self):
        with self.assertRaises(ValueError):
            quality.evaluate([row(1), row(1)], [1], [])
    def test_exposure_rejected(self):
        with self.assertRaises(ValueError):
            quality.evaluate([row(1)], [1], [1])
    def test_missing_id_rejected(self):
        with self.assertRaises(ValueError):
            quality.evaluate([row(1)], [1, 2], [])
    def test_small_identical_panel_inconclusive(self):
        result = quality.evaluate([row(1)], [1], [])
        self.assertFalse(result["quality_passed"])
    def test_large_identical_panel_passes_quality_only(self):
        ids = list(range(1000))
        result = quality.evaluate([row(i) for i in ids], ids, [])
        self.assertTrue(result["quality_passed"])
        self.assertFalse(result["promotion_authorized"])
    def test_accuracy_loss_fails(self):
        ids = list(range(1000))
        result = quality.evaluate([row(i, compact=1) for i in ids], ids, [])
        self.assertFalse(result["quality_passed"])
