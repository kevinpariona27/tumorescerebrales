"""Attribution maps of the external linear probe (S4 of odd/tasks/reviewer-round2.md)."""

import unittest

import numpy as np
import torch


class ProbeNetTest(unittest.TestCase):
    def test_probe_logit_equals_fitted_pipeline(self):
        import timm
        from src.domain_shift import _logreg
        from src.probe_cam import ProbeNet

        torch.manual_seed(0)
        encoder = timm.create_model("resnet18", pretrained=False, num_classes=0).eval()
        x = torch.randn(12, 3, 64, 64)
        with torch.inference_mode():
            feats = encoder(x).numpy()
        y = np.array([0, 1] * 6)
        pipe = _logreg(1.0).fit(feats, y)
        net = ProbeNet(encoder, pipe).eval()
        with torch.inference_mode():
            logits = net(x)
        self.assertEqual(tuple(logits.shape), (12, 2))
        np.testing.assert_allclose(logits[:, 1].numpy(), pipe.decision_function(feats), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(torch.softmax(logits, dim=1)[:, 1].numpy(), pipe.predict_proba(feats)[:, 1],
                                   rtol=1e-4, atol=1e-5)

    def test_grad_cam_runs_on_probe(self):
        import timm
        from src.domain_shift import _logreg
        from src.probe_cam import ProbeNet
        from src.shortcut_cam import grad_cam

        torch.manual_seed(0)
        encoder = timm.create_model("resnet18", pretrained=False, num_classes=0).eval()
        x = torch.randn(8, 3, 64, 64)
        with torch.inference_mode():
            feats = encoder(x).numpy()
        net = ProbeNet(encoder, _logreg(1.0).fit(feats, np.array([0, 1] * 4))).eval()
        cam = grad_cam(net, x[:1], 1)
        self.assertEqual(cam.shape, (64, 64))
        self.assertLessEqual(cam.max(), 1.0)


class TissueMaskTest(unittest.TestCase):
    def test_bone_ring_encloses_intracranial_region(self):
        from src.probe_cam import tissue_masks

        yy, xx = np.mgrid[:100, :100]
        r = np.hypot(yy - 50, xx - 50)
        gray = np.zeros((100, 100), dtype=np.uint8)
        gray[r < 40] = 255   # skull
        gray[r < 35] = 100   # brain
        gray[r < 5] = 20     # ventricle
        m = tissue_masks(gray)
        self.assertTrue(m["bone"][50, 87])
        self.assertTrue(m["intracranial"][50, 50])
        self.assertTrue(m["intracranial"][50, 70])
        self.assertFalse(m["intracranial"][50, 87])
        self.assertFalse(m["head"][2, 2])
        self.assertFalse((m["bone"] & m["intracranial"]).any())

    def test_cam_fractions_sum_to_one(self):
        from src.probe_cam import cam_fractions, tissue_masks

        yy, xx = np.mgrid[:100, :100]
        r = np.hypot(yy - 50, xx - 50)
        gray = np.where(r < 40, 255, 0).astype(np.uint8)
        gray[r < 35] = 100
        cam = np.random.default_rng(0).random((100, 100))
        out = cam_fractions(cam, tissue_masks(gray))
        self.assertAlmostEqual(sum(out[f"cam_{k}"] for k in ("bone", "intracranial", "other_head", "outside_head")),
                               1.0)
        self.assertAlmostEqual(sum(out[f"area_{k}"] for k in ("bone", "intracranial", "other_head", "outside_head")),
                               1.0)
        self.assertGreater(out["area_intracranial"], 0.3)


class SlicePositionTest(unittest.TestCase):
    def test_relative_position_within_each_patient_stack(self):
        import pandas as pd
        from src.probe_cam import relative_position

        images = pd.DataFrame({"patient": ["a"] * 3 + ["b"] * 2, "slab": [10, 15, 20, 3, 4],
                               "path": list("pqrst"), "source": "sysu"})
        slices = pd.DataFrame({"path": ["q", "r", "s"], "patient": ["a", "a", "b"]})
        out = relative_position(slices, images)
        self.assertEqual(out.rel_position.tolist(), [0.5, 1.0, 0.0])


if __name__ == "__main__":
    unittest.main()
