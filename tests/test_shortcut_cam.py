"""Phase 5: head mask, Grad-CAM and background masking."""

import unittest

import numpy as np
import timm
import torch
from PIL import Image

from src import shortcut_cam as sc


def _synthetic_slice(size: int = 224) -> np.ndarray:
    """Dark background, a bright head disk with a dark hole, and a text blob in a corner."""
    img = np.zeros((size, size), dtype=np.uint8)
    yy, xx = np.mgrid[:size, :size]
    img[(yy - 112) ** 2 + (xx - 112) ** 2 < 70 ** 2] = 120
    img[(yy - 112) ** 2 + (xx - 112) ** 2 < 10 ** 2] = 0
    img[5:15, 5:40] = 255
    return img


class HeadMaskTest(unittest.TestCase):
    def test_keeps_largest_component_filled_and_drops_corner_text(self):
        mask = sc.head_mask(_synthetic_slice())
        self.assertTrue(mask[112, 112])
        self.assertTrue(mask[112, 60])
        self.assertFalse(mask[10, 20])
        self.assertFalse(mask[0, 223])

    def test_apply_mask_blanks_outside(self):
        rgb = Image.fromarray(np.stack([_synthetic_slice()] * 3, axis=-1))
        mask = sc.head_mask(_synthetic_slice())
        out = np.asarray(sc.apply_mask(rgb, mask))
        self.assertEqual(out[10, 20].tolist(), [0, 0, 0])
        self.assertEqual(out[112, 60].tolist(), [120, 120, 120])


class MaskedDatasetTest(unittest.TestCase):
    def test_dataset_masks_background_and_caches_both_versions_separately(self):
        import tempfile
        from pathlib import Path
        from src.train_comparison import BrainTumorCTDataset

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "slice.png"
            Image.fromarray(_synthetic_slice()).save(path)
            labels = np.array([1])
            plain = BrainTumorCTDataset([path], labels, cache_size=224)[0][0]
            masked = BrainTumorCTDataset([path], labels, cache_size=224, mask_background=True)[0][0]
            plain_again = BrainTumorCTDataset([path], labels, cache_size=224)[0][0]
        self.assertEqual(np.asarray(plain)[10, 20].tolist(), [255, 255, 255])
        self.assertEqual(np.asarray(masked)[10, 20].tolist(), [0, 0, 0])
        self.assertEqual(np.asarray(masked)[112, 60].tolist(), [120, 120, 120])
        self.assertEqual(np.asarray(plain_again)[10, 20].tolist(), [255, 255, 255])


class GradCamTest(unittest.TestCase):
    def test_cam_shape_range_and_fraction(self):
        torch.manual_seed(0)
        model = timm.create_model("resnet18", pretrained=False, num_classes=2).eval()
        cam = sc.grad_cam(model, torch.randn(1, 3, 64, 64), target=1)
        self.assertEqual(cam.shape, (64, 64))
        self.assertGreaterEqual(cam.min(), 0.0)
        self.assertLessEqual(cam.max(), 1.0 + 1e-6)

    def test_fraction_inside(self):
        cam = np.zeros((4, 4))
        cam[0, 0], cam[3, 3] = 3.0, 1.0
        mask = np.zeros((4, 4), dtype=bool)
        mask[0, 0] = True
        self.assertAlmostEqual(sc.cam_fraction_inside(cam, mask), 0.75)
        self.assertEqual(sc.cam_fraction_inside(np.zeros((4, 4)), mask), 0.0)


if __name__ == "__main__":
    unittest.main()
