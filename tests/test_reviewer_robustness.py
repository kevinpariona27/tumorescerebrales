"""Reviewer robustness experiments: background-only mask, neighbor strata, export split, harmonization."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from tests.test_shortcut_cam import _synthetic_slice


class BackgroundOnlyMaskTest(unittest.TestCase):
    def test_keep_background_blanks_head_and_keeps_text(self):
        from src.masking import apply_mask_mode

        rgb = Image.fromarray(np.stack([_synthetic_slice()] * 3, axis=-1))
        out = np.asarray(apply_mask_mode(rgb, "background"))
        self.assertEqual(out[10, 20].tolist(), [255, 255, 255])
        self.assertEqual(out[112, 60].tolist(), [0, 0, 0])

    def test_background_mode_removes_faint_skull_rim_outside_head_mask(self):
        from src.masking import apply_mask_mode

        img = _synthetic_slice()
        yy, xx = np.mgrid[:224, :224]
        r2 = (yy - 112) ** 2 + (xx - 112) ** 2
        img[(r2 >= 70 ** 2) & (r2 < 72 ** 2)] = 15  # anti-aliased rim below the head threshold
        rgb = Image.fromarray(np.stack([img] * 3, axis=-1))
        out = np.asarray(apply_mask_mode(rgb, "background"))
        self.assertEqual(out[112, 112 + 71].tolist(), [0, 0, 0])
        self.assertEqual(out[10, 20].tolist(), [255, 255, 255])

    def test_modes_none_and_head_match_previous_behavior(self):
        from src.masking import apply_mask_mode, mask_background

        rgb = Image.fromarray(np.stack([_synthetic_slice()] * 3, axis=-1))
        self.assertTrue(np.array_equal(np.asarray(apply_mask_mode(rgb, "none")), np.asarray(rgb)))
        self.assertTrue(np.array_equal(np.asarray(apply_mask_mode(rgb, "head")), np.asarray(mask_background(rgb))))
        with self.assertRaises(ValueError):
            apply_mask_mode(rgb, "brain")

    def test_dataset_background_mode_is_cached_apart_from_head_mode(self):
        from src.train_comparison import BrainTumorCTDataset

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "slice.png"
            Image.fromarray(_synthetic_slice()).save(path)
            labels = np.array([1])
            head = BrainTumorCTDataset([path], labels, cache_size=224, mask_background=True)[0][0]
            back = BrainTumorCTDataset([path], labels, cache_size=224, mask_mode="background")[0][0]
            legacy = BrainTumorCTDataset([path], labels, cache_size=224, mask_background=True)[0][0]
        self.assertEqual(np.asarray(head)[112, 60].tolist(), [120, 120, 120])
        self.assertEqual(np.asarray(back)[112, 60].tolist(), [0, 0, 0])
        self.assertEqual(np.asarray(back)[10, 20].tolist(), [255, 255, 255])
        self.assertEqual(np.asarray(legacy)[10, 20].tolist(), [0, 0, 0])


class NeighborStrataTest(unittest.TestCase):
    def test_min_hamming_to_reference(self):
        from src.robustness import min_hamming_to

        ref = np.array([0b0000, 0b1111], dtype=np.uint64)
        query = np.array([0b0001, 0b0111, 0b1111], dtype=np.uint64)
        self.assertEqual(min_hamming_to(query, ref).tolist(), [1, 1, 0])

    def test_label_conflicting_groups_lists_only_mixed_groups(self):
        from src.robustness import label_conflicting_groups

        df = pd.DataFrame({"path": list("abcdef"), "label": [0, 1, 0, 0, 1, 1], "group": [1, 1, 2, 2, 3, -1],
                           "excluded": [False] * 5 + [True]})
        out = label_conflicting_groups(df)
        self.assertEqual(sorted(out.path), ["a", "b"])
        self.assertEqual(set(out.group), {1})

    def test_closest_cross_label_pair_per_group(self):
        from src.robustness import closest_cross_label_pairs

        df = pd.DataFrame({"group": [1, 1, 1], "label": [0, 0, 1], "path": ["a", "b", "c"],
                           "phash_hex": ["000000000000000f", "0000000000000000", "0000000000000001"]})
        out = closest_cross_label_pairs(df)
        self.assertEqual(out.loc[0, ["path_healthy", "path_tumor", "distance"]].tolist(), ["b", "c", 1])

    def test_group_metrics_per_key(self):
        from src.robustness import group_metrics

        y = np.array([0, 1, 0, 1, 0, 0])
        p = np.array([0.1, 0.9, 0.6, 0.4, 0.2, 0.3])
        out = group_metrics(y, p, np.array(["a", "a", "b", "b", "c", "c"])).set_index("key")
        self.assertEqual(out.loc["a", "sensitivity"], 1.0)
        self.assertEqual(out.loc["b", "specificity"], 0.0)
        self.assertTrue(np.isnan(out.loc["c", "auroc"]))
        self.assertTrue(np.isnan(out.loc["c", "sensitivity"]))

    def test_stratified_metrics_split_by_neighbor_flag(self):
        from src.robustness import stratum_metrics

        y = np.array([0, 1, 0, 1])
        p = np.array([0.1, 0.9, 0.8, 0.2])
        near = np.array([True, True, False, False])
        out = stratum_metrics(y, p, near)
        self.assertAlmostEqual(out["near"]["f1_macro"], 1.0)
        self.assertAlmostEqual(out["far"]["f1_macro"], 0.0)
        self.assertEqual(out["near"]["n"], 2)


class ExportSplitTest(unittest.TestCase):
    def test_leave_one_export_out_keeps_groups_and_exports_apart(self):
        from src.robustness import leave_one_export_out

        rng = np.random.default_rng(0)
        n = 200
        exports = np.array(["640x640 jpg"] * 140 + ["512x512 png"] * 60)
        groups = np.arange(n)
        groups[140] = groups[0]  # a group spanning both exports must leave the test set
        labels = rng.integers(0, 2, n)
        split = leave_one_export_out(exports, groups, labels, "640x640 jpg", val_fraction=0.15, seed=0)
        self.assertTrue(np.all(exports[split["train"]] == "640x640 jpg"))
        self.assertTrue(np.all(exports[split["val"]] == "640x640 jpg"))
        self.assertTrue(np.all(exports[split["test"]] != "640x640 jpg"))
        self.assertNotIn(140, split["test"].tolist())
        self.assertFalse(set(groups[split["train"]]) & set(groups[split["val"]]))
        self.assertEqual(len(split["train"]) + len(split["val"]), 140)
        self.assertEqual(len(split["test"]), 59)


class ProbeControlEncoderTest(unittest.TestCase):
    def test_random_encoder_is_deterministic_and_headless(self):
        import torch
        from src.domain_shift import _encoder

        a, b = _encoder("random", "mobilenetv4"), _encoder("random", "mobilenetv4")
        for (_, pa), (_, pb) in zip(a.state_dict().items(), b.state_dict().items()):
            self.assertTrue(torch.equal(pa, pb))
        with torch.inference_mode():
            out = a.eval()(torch.zeros(1, 3, 224, 224))
        self.assertEqual(out.ndim, 2)
        with self.assertRaises(ValueError):
            _encoder("other", "mobilenetv4")


class MedicalEncoderTest(unittest.TestCase):
    def test_medical_encoder_is_one_architecture_and_others_keep_models(self):
        from src.domain_shift import encoder_models

        self.assertEqual(encoder_models("biomedclip", ["mobilenetv4", "repvit"]), ["vit-b16"])
        self.assertEqual(encoder_models("imagenet", ["mobilenetv4", "repvit"]), ["mobilenetv4", "repvit"])

    def test_biomedclip_uses_clip_normalization_and_others_imagenet(self):
        from torchvision import transforms
        from src.domain_shift import encoder_transform

        def norm(tf):
            return next(t for t in tf.transforms if isinstance(t, transforms.Normalize))

        self.assertAlmostEqual(norm(encoder_transform("biomedclip", 224)).mean[0], 0.48145466)
        self.assertAlmostEqual(norm(encoder_transform("imagenet", 224)).mean[0], 0.485)

    def test_biomedclip_encoder_loads_vision_trunk(self):
        import torch
        from src.domain_shift import BIOMEDCLIP_REPO, _biomedclip_weights, _encoder

        try:
            path = _biomedclip_weights(local_only=True)
        except Exception:
            self.skipTest(f"{BIOMEDCLIP_REPO} weights not in the local cache")
        net = _encoder("biomedclip", "vit-b16").eval()
        ref = torch.load(path, map_location="cpu", weights_only=True)["visual.trunk.patch_embed.proj.weight"]
        self.assertTrue(torch.equal(net.patch_embed.proj.weight, ref))
        with torch.inference_mode():
            self.assertEqual(tuple(net(torch.zeros(1, 3, 224, 224)).shape), (1, 768))


class HarmonizationTest(unittest.TestCase):
    def test_match_to_reference_maps_head_pixels_and_keeps_background(self):
        from src.robustness import match_to_reference, reference_quantiles

        rng = np.random.default_rng(0)
        ref_values = rng.normal(150, 10, 5000).clip(0, 255)
        q = reference_quantiles(ref_values)
        gray = np.zeros((64, 64), dtype=np.uint8)
        gray[16:48, 16:48] = rng.normal(60, 5, (32, 32)).clip(0, 255).astype(np.uint8)
        mask = gray > 0
        out = match_to_reference(gray, mask, q)
        self.assertEqual(out.dtype, np.uint8)
        self.assertEqual(int(out[0, 0]), 0)
        self.assertAlmostEqual(float(out[mask].mean()), 150, delta=3)
        # monotone: ordering of head pixels is preserved
        order = np.argsort(gray[mask], kind="stable")
        self.assertTrue(np.all(np.diff(out[mask][order].astype(int)) >= 0))


class ExternalPowerTest(unittest.TestCase):
    def test_hanley_mcneil_standard_error(self):
        from src.robustness import hanley_mcneil_se

        # Hanley & McNeil (1982): AUC 0.5 with 100 positives and 20 negatives
        q1, q2 = 0.5 / 1.5, 2 * 0.25 / 1.5
        expected = np.sqrt((0.25 + 99 * (q1 - 0.25) + 19 * (q2 - 0.25)) / 2000)
        self.assertAlmostEqual(hanley_mcneil_se(0.5, 100, 20), expected)
        self.assertLess(hanley_mcneil_se(0.5, 100, 200), hanley_mcneil_se(0.5, 100, 20))

    def test_min_detectable_auc_shrinks_with_more_negatives(self):
        from src.robustness import hanley_mcneil_se, min_detectable_auc

        auc = min_detectable_auc(100, 20)
        self.assertGreater(auc, 0.6)
        self.assertLess(auc, 0.8)
        # at the detectable AUC, a one-sided z test against 0.5 reaches 80% power
        z = (auc - 0.5 - 1.959964 * hanley_mcneil_se(0.5, 100, 20)) / hanley_mcneil_se(auc, 100, 20)
        self.assertAlmostEqual(z, 0.841621, places=3)
        self.assertLess(min_detectable_auc(100, 220), auc)


class TuningOverlapTest(unittest.TestCase):
    def test_f1_excluding_drops_tuning_images_by_class_and_name(self):
        from src.robustness import f1_excluding

        y = np.array([0, 1, 0, 1])
        pred = np.array([0, 1, 1, 0])
        paths = ["D:/a/Healthy/x.png", "D:/a/Tumor/y.png", "D:/a/Healthy/z.png", "D:/a/Tumor/w.png"]
        excluded = {"Healthy/z.png", "Tumor/w.png"}  # the two errors
        out = f1_excluding(y, pred, paths, excluded)
        self.assertAlmostEqual(out["f1"], 1.0)
        self.assertEqual(out["n"], 2)
        self.assertAlmostEqual(f1_excluding(y, pred, paths, set())["f1"], 0.5)
        empty = f1_excluding(y, pred, paths, {"Healthy/x.png", "Tumor/y.png", "Healthy/z.png", "Tumor/w.png"})
        self.assertTrue(np.isnan(empty["f1"]))
        self.assertEqual(empty["n"], 0)

    def test_image_key_ignores_root_and_separator(self):
        from src.robustness import image_key

        self.assertEqual(image_key("C:\\data\\Tumor\\a (1).jpg"), image_key("/other/Tumor/a (1).jpg"))


if __name__ == "__main__":
    unittest.main()
