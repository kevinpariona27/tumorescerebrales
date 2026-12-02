"""Domain-shift classifier and external linear probe: grouped splits, AUROC on synthetic data, histograms."""

import unittest

import numpy as np
import pandas as pd

from src import domain_shift as ds


def _external(n_pos=30, n_neg=30, slices=6, signal=2.0, seed=0):
    rng = np.random.default_rng(seed)
    rows, feats = [], []
    for i in range(n_pos + n_neg):
        label = int(i < n_pos)
        group = "meningioma" if label else "cerebrovascular-disease"
        for s in range(slices):
            rows.append({"patient": f"p{i}", "group": group, "label": label, "slab": s})
            feats.append(rng.normal(size=8) + (signal * label if s < 3 else 0.0))
    return pd.DataFrame(rows), np.asarray(feats)


class SplitTest(unittest.TestCase):
    def test_repeated_group_splits_keep_patients_whole_and_cover_all(self):
        meta, _ = _external()
        for train, test in ds.repeated_group_splits(meta.label.to_numpy(), meta.patient.to_numpy(), n_splits=5,
                                                    n_repeats=2, seed=0)[:5]:
            self.assertFalse(set(meta.patient.iloc[train]) & set(meta.patient.iloc[test]))
        first_repeat = ds.repeated_group_splits(meta.label.to_numpy(), meta.patient.to_numpy(), 5, 2, 0)[:5]
        tested = np.concatenate([t for _, t in first_repeat])
        self.assertEqual(sorted(tested.tolist()), list(range(len(meta))))


class DomainTest(unittest.TestCase):
    def test_domain_auc_separable_and_random(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(200, 5))
        domain = np.r_[np.zeros(100), np.ones(100)].astype(int)
        groups = np.arange(200) // 2
        shifted = X + domain[:, None] * 3.0
        self.assertGreater(ds.domain_auc(shifted, domain, groups)["auc_mean"], 0.95)
        self.assertLess(abs(ds.domain_auc(X, domain, groups)["auc_mean"] - 0.5), 0.15)

    def test_head_histogram_sums_to_one_inside_head(self):
        gray = np.zeros((64, 64), dtype=np.uint8)
        gray[16:48, 16:48] = 120
        gray[30:34, 30:34] = 200
        h = ds.head_histogram(gray, bins=8)
        self.assertEqual(h.shape, (8,))
        self.assertAlmostEqual(h.sum(), 1.0)
        self.assertEqual(h[0], 0.0)  # background excluded


class ProbeTest(unittest.TestCase):
    def test_probe_recovers_signal_at_patient_level(self):
        meta, X = _external()
        out = ds.external_probe(X, meta, n_splits=5, n_repeats=2, seed=0, c_grid=(0.01, 0.1, 1.0))
        self.assertGreater(out["auc_repeats"].min(), 0.9)
        self.assertEqual(len(out["patients"]), meta.patient.nunique())
        self.assertIn("top3", out["patients"].columns)

    def test_probe_near_chance_without_signal(self):
        meta, X = _external(signal=0.0, seed=1)
        out = ds.external_probe(X, meta, n_splits=5, n_repeats=2, seed=0, c_grid=(0.01, 0.1, 1.0))
        self.assertLess(abs(out["auc_repeats"].mean() - 0.5), 0.2)


if __name__ == "__main__":
    unittest.main()
