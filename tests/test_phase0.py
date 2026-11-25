"""Phase 0 tests: configuration, seeding and corrected clinical metrics."""

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.config import load_config
from src.evaluate import compute_binary_test_metrics
from src.reproducibility import make_generator, set_seed


class ConfigTests(unittest.TestCase):
    def _write(self, text: str) -> Path:
        tmp = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8")
        tmp.write(text)
        tmp.close()
        self.addCleanup(os.unlink, tmp.name)
        return Path(tmp.name)

    def test_loads_yaml_and_applies_overrides(self):
        path = self._write("data:\n  dataset_dir: C:/data\ntraining:\n  lr: 0.001\n  epochs: 20\n")
        cfg = load_config(path, overrides={"training.lr": 0.01})
        self.assertEqual(cfg["training"]["lr"], 0.01)
        self.assertEqual(cfg["training"]["epochs"], 20)

    def test_none_override_keeps_yaml_value(self):
        path = self._write("training:\n  epochs: 20\n")
        cfg = load_config(path, overrides={"training.epochs": None})
        self.assertEqual(cfg["training"]["epochs"], 20)

    def test_env_var_overrides_dataset_dir(self):
        path = self._write("data:\n  dataset_dir: C:/data\n")
        os.environ["CT_DATASET_DIR"] = "D:/other"
        self.addCleanup(os.environ.pop, "CT_DATASET_DIR")
        self.assertEqual(load_config(path)["data"]["dataset_dir"], "D:/other")

    def test_repository_config_is_valid(self):
        cfg = load_config(Path(__file__).resolve().parent.parent / "configs" / "experiment.yaml")
        self.assertEqual(cfg["splits"]["n_folds"], 5)
        self.assertGreaterEqual(len(cfg["splits"]["seeds"]), 3)
        self.assertIn("phash_hamming_threshold", cfg["dedup"])


class SeedTests(unittest.TestCase):
    def test_set_seed_makes_torch_and_numpy_repeatable(self):
        set_seed(123)
        a = (torch.rand(5), np.random.rand(5))
        set_seed(123)
        b = (torch.rand(5), np.random.rand(5))
        self.assertTrue(torch.equal(a[0], b[0]))
        np.testing.assert_array_equal(a[1], b[1])

    def test_set_seed_enables_deterministic_cudnn(self):
        set_seed(1, deterministic=True)
        self.assertTrue(torch.backends.cudnn.deterministic)
        self.assertFalse(torch.backends.cudnn.benchmark)

    def test_generator_is_seeded(self):
        self.assertTrue(torch.equal(
            torch.randperm(10, generator=make_generator(7)),
            torch.randperm(10, generator=make_generator(7)),
        ))


class BinaryMetricsTests(unittest.TestCase):
    def test_sensitivity_is_tumor_recall_not_macro_recall(self):
        # Confusion matrix reported for MobileNetV4: [[342, 3], [12, 336]]
        y_true = np.array([0] * 345 + [1] * 348)
        y_pred = np.array([0] * 342 + [1] * 3 + [0] * 12 + [1] * 336)
        y_prob = y_pred.astype(float)
        m = compute_binary_test_metrics(y_true, y_pred, y_prob)
        self.assertAlmostEqual(m["sensitivity"], 336 / 348, places=4)
        self.assertAlmostEqual(m["specificity"], 342 / 345, places=4)
        self.assertAlmostEqual(m["balanced_accuracy"], (336 / 348 + 342 / 345) / 2, places=4)
        self.assertAlmostEqual(m["accuracy"], 678 / 693, places=4)
        self.assertEqual(m["confusion_matrix"], [[342, 3], [12, 336]])


if __name__ == "__main__":
    unittest.main()
