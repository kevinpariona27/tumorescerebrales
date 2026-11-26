"""T1 linear-probe tests: converged logistic regression on frozen features."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.linear_probe import (
    build_feature_extractor,
    extract_features,
    fit_linear_probe,
    is_grid_edge,
    select_c,
)


def _blobs(n: int, seed: int, shift: float = 3.0):
    rng = np.random.default_rng(seed)
    y = np.repeat([0, 1], n // 2)
    X = rng.normal(size=(n, 20)) + shift * y[:, None] * np.eye(20)[0]
    return X.astype(np.float32), y


class LinearProbeFitTests(unittest.TestCase):
    def test_fits_to_convergence_and_selects_c_on_validation(self):
        X_tr, y_tr = _blobs(200, 0)
        X_val, y_val = _blobs(100, 1)
        grid = [1e-3, 1e-2, 1e-1, 1.0, 10.0]
        probe, info = fit_linear_probe(X_tr, y_tr, X_val, y_val, c_grid=grid)
        self.assertTrue(info["converged"])
        self.assertIn(info["C"], grid)
        self.assertGreater(info["val_f1"], 0.9)
        self.assertEqual(len(info["trials"]), len(grid))
        self.assertEqual(probe.predict(X_val).shape, (100,))

    def test_scaler_is_fitted_on_training_features_only(self):
        X_tr, y_tr = _blobs(200, 0)
        X_val, y_val = _blobs(100, 1, shift=6.0)
        probe, _ = fit_linear_probe(X_tr, y_tr, X_val, y_val, c_grid=[1.0])
        np.testing.assert_allclose(probe.named_steps["scaler"].mean_, X_tr.mean(axis=0), rtol=1e-5, atol=1e-6)

    def test_select_c_prefers_f1_then_lower_log_loss(self):
        trials = [
            {"C": 0.1, "val_f1": 0.95, "val_log_loss": 0.20},
            {"C": 1.0, "val_f1": 0.97, "val_log_loss": 0.15},
            {"C": 10.0, "val_f1": 0.97, "val_log_loss": 0.10},
        ]
        self.assertEqual(select_c(trials), 10.0)

    def test_grid_edge_detection(self):
        grid = [1e-3, 1e-2, 1e-1]
        self.assertTrue(is_grid_edge(1e-3, grid))
        self.assertTrue(is_grid_edge(1e-1, grid))
        self.assertFalse(is_grid_edge(1e-2, grid))


class FeatureExtractionTests(unittest.TestCase):
    def test_pooled_features_have_backbone_width_and_are_deterministic(self):
        model = build_feature_extractor("resnet18", pretrained=False)
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for i in range(3):
                p = Path(tmp) / f"img{i}.png"
                Image.fromarray(rng.integers(0, 255, (80, 70), dtype=np.uint8)).save(p)
                paths.append(p)
            a = extract_features(model, paths, img_size=64, device=torch.device("cpu"), batch_size=2)
            b = extract_features(model, paths, img_size=64, device=torch.device("cpu"), batch_size=2)
        self.assertEqual(a.shape, (3, 512))
        np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    unittest.main()
