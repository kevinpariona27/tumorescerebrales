"""Phase 2 tests: transfer-learning treatments, LR selection and result aggregation."""

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn

from src.aggregate import collect_runs, summarize_runs
from src.treatments import apply_treatment, backbone_layer_groups, set_frozen_norm_eval
from src.tune_lr import select_best_lr

CATALOG_IDS = {
    "mobilenetv4": "mobilenetv4_conv_small.e2400_r224_in1k",
    "repvit": "repvit_m1.dist_in1k",
    "shvit": "shvit_s1.in1k",
    "mobilenetv3": "mobilenetv3_large_100.ra_in1k",
    "resnet18": "resnet18.a1_in1k",
}


def _model(key: str) -> nn.Module:
    return timm.create_model(CATALOG_IDS[key], pretrained=False, num_classes=2)


def _head_names(model: nn.Module) -> set:
    head_ids = {id(p) for p in model.get_classifier().parameters()}
    return {n for n, p in model.named_parameters() if id(p) in head_ids}


class TreatmentTests(unittest.TestCase):
    def test_backbone_groups_are_fine_grained_and_exclude_head(self):
        for key in CATALOG_IDS:
            model = _model(key)
            groups = backbone_layer_groups(model)
            self.assertGreaterEqual(len(groups), 8, key)
            flat = [n for g in groups for n in g]
            self.assertEqual(len(flat), len(set(flat)), key)
            self.assertFalse(set(flat) & _head_names(model), key)
            self.assertEqual(set(flat) | _head_names(model), {n for n, _ in model.named_parameters()}, key)

    def test_t1_trains_only_the_classifier(self):
        for key in CATALOG_IDS:
            model = _model(key)
            info = apply_treatment(model, "t1_frozen")
            trainable = {n for n, p in model.named_parameters() if p.requires_grad}
            self.assertEqual(trainable, _head_names(model), key)
            self.assertEqual(info["unfrozen_backbone_groups"], 0)

    def test_t2_unfreezes_last_quarter_of_backbone_groups(self):
        for key in CATALOG_IDS:
            model = _model(key)
            groups = backbone_layer_groups(model)
            info = apply_treatment(model, "t2_unfreeze_25")
            k = math.ceil(0.25 * len(groups))
            params = dict(model.named_parameters())
            self.assertEqual(info["unfrozen_backbone_groups"], k, key)
            self.assertTrue(all(params[n].requires_grad for g in groups[-k:] for n in g), key)
            self.assertFalse(any(params[n].requires_grad for g in groups[:-k] for n in g), key)
            self.assertTrue(all(params[n].requires_grad for n in _head_names(model)), key)

    def test_t3_trains_everything(self):
        model = _model("repvit")
        info = apply_treatment(model, "t3_full")
        self.assertTrue(all(p.requires_grad for p in model.parameters()))
        self.assertEqual(info["trainable_parameters"], sum(p.numel() for p in model.parameters()))

    def test_unknown_treatment_is_rejected(self):
        with self.assertRaises(ValueError):
            apply_treatment(_model("resnet18"), "t9")

    def test_frozen_batchnorm_statistics_do_not_change_in_t1(self):
        model = _model("resnet18")
        apply_treatment(model, "t1_frozen")
        model.train()
        set_frozen_norm_eval(model)
        before = model.bn1.running_mean.clone()
        with torch.no_grad():
            model(torch.randn(4, 3, 64, 64) * 5 + 3)
        self.assertTrue(torch.equal(before, model.bn1.running_mean))
        self.assertFalse(model.bn1.training)

    def test_trainable_batchnorm_stays_in_train_mode_in_t2(self):
        model = _model("resnet18")
        apply_treatment(model, "t2_unfreeze_25")
        model.train()
        set_frozen_norm_eval(model)
        self.assertFalse(model.bn1.training)  # stem is frozen in T2
        self.assertTrue(model.layer4[-1].bn2.training)  # last block is trainable


class LrGridAndStaleRunTests(unittest.TestCase):
    def test_treatment_specific_grid_overrides_default(self):
        from src.tune_lr import lr_grid_for

        tune = {"lr_grid": [1e-4, 3e-4, 1e-3], "lr_grid_by_treatment": {"t1_frozen": [1e-4, 1e-3, 1e-2]}}
        self.assertEqual(lr_grid_for(tune, "t1_frozen"), [1e-4, 1e-3, 1e-2])
        self.assertEqual(lr_grid_for(tune, "t3_full"), [1e-4, 3e-4, 1e-3])
        self.assertEqual(lr_grid_for({"lr_grid": [1e-4]}, "t1_frozen"), [1e-4])

    def test_existing_run_is_reused_only_with_the_same_lr(self):
        from src.train_comparison import existing_run_is_current

        self.assertTrue(existing_run_is_current({"lr": 1e-3}, 1e-3))
        self.assertFalse(existing_run_is_current({"lr": 1e-3}, 3e-3))
        self.assertFalse(existing_run_is_current({}, 1e-3))


class LrSelectionTests(unittest.TestCase):
    def test_selects_highest_f1_then_lowest_loss(self):
        trials = [
            {"lr": 1e-4, "val_f1": 0.90, "val_loss": 0.30},
            {"lr": 3e-4, "val_f1": 0.95, "val_loss": 0.25},
            {"lr": 1e-3, "val_f1": 0.95, "val_loss": 0.20},
        ]
        self.assertEqual(select_best_lr(trials), 1e-3)


class SourceCompilesTests(unittest.TestCase):
    def test_every_src_module_compiles(self):
        import py_compile

        for path in (Path(__file__).resolve().parent.parent / "src").glob("*.py"):
            py_compile.compile(str(path), doraise=True)


class ImageCacheTests(unittest.TestCase):
    def test_cached_samples_equal_uncached_samples(self):
        from PIL import Image

        from src.train_comparison import BrainTumorCTDataset, get_data_transforms

        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "img.png"
            Image.fromarray(rng.integers(0, 255, (317, 291), dtype=np.uint8)).save(path)
            _, eval_tf = get_data_transforms(224)
            plain = BrainTumorCTDataset([path], np.array([1]), transform=eval_tf)
            cached = BrainTumorCTDataset([path], np.array([1]), transform=eval_tf, cache_size=224)
            first, second = cached[0][0], cached[0][0]  # cache miss, then hit
            self.assertTrue(torch.equal(plain[0][0], first))
            self.assertTrue(torch.equal(first, second))


class HybridMappingTests(unittest.TestCase):
    def test_fold_paths_map_to_cache_rows_by_class_and_filename(self):
        from src.train_hybrid import map_paths_to_cache

        cache = np.array([r"C:\data\Healthy\a (1).jpg", r"C:\data\Tumor\a (1).jpg", r"C:\data\Tumor\b.png"])
        fold = [Path("D:/moved/Tumor/b.png"), Path("D:/moved/Healthy/a (1).jpg")]
        self.assertEqual(map_paths_to_cache(cache, fold).tolist(), [2, 0])

    def test_missing_image_raises(self):
        from src.train_hybrid import map_paths_to_cache

        with self.assertRaises(KeyError):
            map_paths_to_cache(np.array([r"C:\data\Healthy\a.jpg"]), [Path("C:/data/Tumor/a.jpg")])


class AggregationTests(unittest.TestCase):
    def test_collects_runs_and_summarizes_mean_std(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for seed, fold, f1 in [(42, 0, 0.90), (42, 1, 0.94), (1337, 0, 0.92)]:
                d = root / f"seed{seed}" / "t3_full" / f"fold{fold}"
                d.mkdir(parents=True)
                (d / "repvit.json").write_text(json.dumps({
                    "model_key": "repvit", "treatment": "t3_full", "seed": seed, "fold": fold, "lr": 1e-4,
                    "accuracy": f1, "f1_score": f1, "sensitivity": f1, "specificity": f1,
                    "balanced_accuracy": f1, "auc_roc": f1,
                    "efficiency": {"latency_ms": 5.0, "total_parameters": 10, "trainable_parameters": 10},
                }), encoding="utf-8")
                (d / "comparison_summary.json").write_text("{}", encoding="utf-8")
            runs = collect_runs(root)
            self.assertEqual(len(runs), 3)
            summary = summarize_runs(runs)
            row = summary[0]
            self.assertEqual(row["n_runs"], 3)
            self.assertAlmostEqual(row["f1_score_mean"], 0.92, places=6)
            self.assertAlmostEqual(row["f1_score_std"], 0.02, places=6)


if __name__ == "__main__":
    unittest.main()
