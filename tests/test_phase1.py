"""Phase 1 tests: perceptual-hash deduplication and leak-free group splits."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.dedup import (
    find_exact_duplicates,
    group_by_similarity,
    hamming_matrix,
    perceptual_hash,
)
from src.splits import audit_folds, load_fold, make_group_folds, save_splits


def _synthetic_image(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((128, 128), dtype=np.float64)
    for _ in range(6):
        cx, cy, r = rng.integers(20, 108, size=2).tolist() + [int(rng.integers(8, 30))]
        yy, xx = np.ogrid[:128, :128]
        img[(xx - cx) ** 2 + (yy - cy) ** 2 < r * r] += rng.uniform(40, 120)
    return np.clip(img, 0, 255).astype(np.uint8)


class PerceptualHashTests(unittest.TestCase):
    def test_near_copy_is_close_and_different_image_is_far(self):
        base = _synthetic_image(0)
        noisy = np.clip(base.astype(int) + np.random.default_rng(1).integers(-3, 4, base.shape), 0, 255).astype(np.uint8)
        other = _synthetic_image(99)
        hashes = np.array([perceptual_hash(base), perceptual_hash(noisy), perceptual_hash(other)], dtype=np.uint64)
        dist = hamming_matrix(hashes)
        self.assertLessEqual(int(dist[0, 1]), 4)
        self.assertGreater(int(dist[0, 2]), 10)
        self.assertEqual(int(dist[0, 0]), 0)

    def test_hamming_matrix_counts_bits(self):
        hashes = np.array([0b0000, 0b1011, 0b1111], dtype=np.uint64)
        dist = hamming_matrix(hashes)
        self.assertEqual(dist.tolist(), [[0, 3, 4], [3, 0, 1], [4, 1, 0]])


class GroupingTests(unittest.TestCase):
    def test_grouping_is_transitive(self):
        # a-b distance 2, b-c distance 2, a-c distance 4; d is far from all.
        hashes = np.array([0b0000, 0b0011, 0b1111, (1 << 40) - 1], dtype=np.uint64)
        md5s = ["a", "b", "c", "d"]
        groups = group_by_similarity(hashes, md5s, threshold=2)
        self.assertEqual(groups[0], groups[1])
        self.assertEqual(groups[1], groups[2])
        self.assertNotEqual(groups[0], groups[3])

    def test_identical_md5_is_grouped_even_with_threshold_zero(self):
        hashes = np.array([0, (1 << 63) - 1], dtype=np.uint64)
        groups = group_by_similarity(hashes, ["x", "x"], threshold=0)
        self.assertEqual(groups[0], groups[1])

    def test_exact_duplicates_keep_first_occurrence(self):
        dup = find_exact_duplicates(["a", "b", "a", "c", "b"])
        self.assertEqual(dup.tolist(), [False, False, True, False, True])


class GroupSplitTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        sizes = rng.integers(1, 5, size=120)
        self.groups = np.repeat(np.arange(len(sizes)), sizes)
        group_label = rng.integers(0, 2, size=len(sizes))
        self.labels = group_label[self.groups]

    def test_no_group_crosses_partitions_and_tests_cover_everything(self):
        folds = make_group_folds(self.labels, self.groups, n_folds=5, val_fraction=0.15, seed=42)
        self.assertEqual(len(folds), 5)
        all_test = np.concatenate([f["test"] for f in folds])
        self.assertEqual(sorted(all_test.tolist()), list(range(len(self.labels))))
        for f in folds:
            parts = [set(self.groups[f[k]].tolist()) for k in ("train", "val", "test")]
            self.assertFalse(parts[0] & parts[1])
            self.assertFalse(parts[0] & parts[2])
            self.assertFalse(parts[1] & parts[2])
            self.assertEqual(len(f["train"]) + len(f["val"]) + len(f["test"]), len(self.labels))
        report = audit_folds(folds, self.groups)
        self.assertEqual(report["leaked_groups_total"], 0)

    def test_audit_detects_leak(self):
        folds = make_group_folds(self.labels, self.groups, n_folds=5, val_fraction=0.15, seed=42)
        leaky = dict(folds[0])
        leaky["test"] = np.concatenate([folds[0]["test"], folds[0]["train"][:1]])
        self.assertGreater(audit_folds([leaky], self.groups)["leaked_groups_total"], 0)

    def test_audit_reports_cross_partition_near_duplicates(self):
        folds = make_group_folds(self.labels, self.groups, n_folds=5, val_fraction=0.15, seed=42)
        hashes = np.zeros(len(self.labels), dtype=np.uint64)  # every image looks identical
        report = audit_folds(folds, self.groups, hashes=hashes, threshold=0)
        self.assertGreater(report["cross_partition_near_duplicates_total"], 0)

    def test_split_is_seed_deterministic(self):
        a = make_group_folds(self.labels, self.groups, 5, 0.15, seed=1)
        b = make_group_folds(self.labels, self.groups, 5, 0.15, seed=1)
        c = make_group_folds(self.labels, self.groups, 5, 0.15, seed=2)
        self.assertTrue(all(np.array_equal(x["test"], y["test"]) for x, y in zip(a, b)))
        self.assertFalse(all(np.array_equal(x["test"], y["test"]) for x, y in zip(a, c)))

    def test_save_and_load_roundtrip(self):
        folds = make_group_folds(self.labels, self.groups, 5, 0.15, seed=42)
        rel_paths = [f"{'Tumor' if y else 'Healthy'}/img_{i}.jpg" for i, y in enumerate(self.labels)]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "folds.json"
            save_splits(out, folds, rel_paths, self.labels, meta={"seed": 42})
            self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["meta"]["seed"], 42)
            fold = load_fold(out, 2, dataset_dir=Path("C:/data"))
            self.assertEqual(len(fold["test"][0]), len(folds[2]["test"]))
            self.assertEqual(fold["test"][1].tolist(), self.labels[folds[2]["test"]].tolist())
            self.assertEqual(fold["test"][0][0], Path("C:/data") / rel_paths[folds[2]["test"][0]])


if __name__ == "__main__":
    unittest.main()
