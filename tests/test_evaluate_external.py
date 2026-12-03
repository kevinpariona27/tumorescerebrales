"""External evaluation: patient aggregation, metrics per group, bootstrap."""

import unittest

import numpy as np
import pandas as pd

from src import evaluate_external as ee


def _patients() -> pd.DataFrame:
    rows = [("meningioma", 1, 0.9), ("meningioma", 1, 0.4), ("pituitary-tumor", 1, 0.7),
            ("cerebrovascular-disease", 0, 0.6), ("cerebrovascular-disease", 0, 0.1),
            ("cq500-normal", 0, 0.2), ("cq500-normal", 0, 0.3)]
    return pd.DataFrame([{"group": g, "label": y, "top3": s, "patient": f"p{i}"} for i, (g, y, s) in enumerate(rows)])


class AggregationTest(unittest.TestCase):
    def test_top3_max_mean_per_patient(self):
        slices = pd.DataFrame({"patient": ["a"] * 5 + ["b"] * 2, "label": [1] * 5 + [0] * 2,
                               "p": [0.1, 0.9, 0.5, 0.8, 0.2, 0.3, 0.1]})
        out = ee.aggregate_patients(slices).set_index("patient")
        self.assertAlmostEqual(out.loc["a", "top3"], (0.9 + 0.8 + 0.5) / 3)
        self.assertAlmostEqual(out.loc["a", "max"], 0.9)
        self.assertAlmostEqual(out.loc["a", "mean"], 0.5)
        self.assertAlmostEqual(out.loc["b", "top3"], 0.2)  # fewer than 3 slices: mean of what there is
        self.assertEqual(out.loc["a", "n_slices"], 5)

    def test_mid_score_skips_bottom_and_top_slices(self):
        slices = pd.DataFrame({"patient": ["a"] * 11, "label": [0] * 11, "slab": range(10, 21),
                               "p": [0.9, 0.9, 0.9, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.9, 0.9]})
        out = ee.aggregate_patients(slices).set_index("patient")
        self.assertAlmostEqual(out.loc["a", "mid"], 0.2)  # relative positions 0.3..0.8 = slabs 13..18
        self.assertAlmostEqual(out.loc["a", "top3"], 0.9)

    def test_single_slice_patient(self):
        slices = pd.DataFrame({"patient": ["a"], "label": [1], "slab": [7], "p": [0.4]})
        out = ee.aggregate_patients(slices).set_index("patient")
        self.assertAlmostEqual(out.loc["a", "top3"], 0.4)
        self.assertAlmostEqual(out.loc["a", "mid"], 0.4)


class MetricsTest(unittest.TestCase):
    def test_sensitivity_specificity_and_auc_per_group(self):
        m = ee.patient_metrics(_patients())
        self.assertAlmostEqual(m["sensitivity"], 2 / 3)
        self.assertAlmostEqual(m["sens_meningioma"], 0.5)
        self.assertAlmostEqual(m["sens_pituitary-tumor"], 1.0)
        self.assertTrue(np.isnan(m["sens_vestibular-schwannoma"]))
        self.assertAlmostEqual(m["spec_cerebrovascular-disease"], 0.5)
        self.assertAlmostEqual(m["spec_cq500-normal"], 1.0)
        self.assertAlmostEqual(m["specificity"], 0.75)
        # tumors {0.9, 0.4, 0.7} vs cq500 {0.2, 0.3}: every pair ranked correctly
        self.assertAlmostEqual(m["auc_vs_cq500-normal"], 1.0)
        # vs cerebrovascular {0.6, 0.1}: 5 of 6 pairs correct
        self.assertAlmostEqual(m["auc_vs_cerebrovascular-disease"], 5 / 6)

    def test_bootstrap_brackets_point_estimate(self):
        ci = ee.bootstrap_ci(_patients(), n_boot=300).set_index("metric")
        for metric in ("sensitivity", "specificity", "auc_vs_all_negatives"):
            self.assertLessEqual(ci.loc[metric, "ci_low"], ci.loc[metric, "value"] + 1e-12)
            self.assertGreaterEqual(ci.loc[metric, "ci_high"], ci.loc[metric, "value"] - 1e-12)
        self.assertNotIn("n_tumor", ci.index)

    def test_summary_over_seeds(self):
        per_seed = pd.DataFrame([{"model_key": "a", "seed": s, "score": "top3", "sensitivity": v, "n_tumor": 3}
                                 for s, v in ((1, 0.5), (2, 0.7), (3, 0.9))])
        out = ee.summarize_over_seeds(per_seed).iloc[0]
        self.assertAlmostEqual(out.sensitivity_mean, 0.7)
        self.assertAlmostEqual(out.sensitivity_min, 0.5)
        self.assertAlmostEqual(out.sensitivity_max, 0.9)
        self.assertNotIn("n_tumor_mean", out.index)

    def test_summary_over_runs_ignores_fold_column(self):
        per_run = pd.DataFrame([{"model_key": "a", "seed": s, "fold": f, "score": "top3", "sensitivity": v}
                                for s, f, v in ((1, 0, 0.5), (1, 1, 0.7), (2, 0, 0.9))])
        out = ee.summarize_over_seeds(per_run).iloc[0]
        self.assertAlmostEqual(out.sensitivity_mean, 0.7)
        self.assertNotIn("fold_mean", out.index)


class RunsTest(unittest.TestCase):
    def test_each_fold_is_a_separate_run(self):
        slices = pd.DataFrame({"model_key": "m", "seed": 1, "fold": [0, 0, 1, 1], "patient": "a", "label": 1,
                               "p": [0.2, 0.4, 0.6, 0.8]})
        out = ee.aggregate_patients(slices).set_index("fold")
        self.assertEqual(len(out), 2)
        self.assertAlmostEqual(out.loc[0, "mean"], 0.3)
        self.assertAlmostEqual(out.loc[1, "mean"], 0.7)

    def test_checkpoint_path_per_seed_and_fold(self):
        from pathlib import Path

        path = ee.checkpoint_path(Path("root"), 1337, 3, "repvit")
        self.assertEqual(path, Path("root/seed1337/t3_full/fold3/checkpoints/best_repvit.pt"))


if __name__ == "__main__":
    unittest.main()
