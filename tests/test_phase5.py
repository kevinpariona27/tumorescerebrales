"""Phase 5: calibration, operating points and shortcut checks."""

import unittest

import numpy as np

from src import clinical as cl


class CalibrationTest(unittest.TestCase):
    def test_ece_of_constant_overconfident_prediction(self):
        y = np.array([1, 1, 1, 1, 0])
        p = np.full(5, 0.9)
        self.assertAlmostEqual(cl.expected_calibration_error(y, p), 0.1)

    def test_ece_is_near_zero_for_calibrated_probabilities(self):
        rng = np.random.default_rng(0)
        p = rng.uniform(size=200000)
        y = (rng.uniform(size=p.size) < p).astype(int)
        self.assertLess(cl.expected_calibration_error(y, p), 0.01)

    def test_brier(self):
        self.assertAlmostEqual(cl.brier_score(np.array([1, 0]), np.array([0.8, 0.4])), (0.04 + 0.16) / 2)

    def test_reliability_bins_skip_empty_bins(self):
        bins = cl.reliability_bins(np.array([1, 0]), np.array([0.95, 0.05]), n_bins=10)
        self.assertEqual(len(bins), 2)
        self.assertEqual(bins[0]["count"], 1)


class OperatingPointTest(unittest.TestCase):
    def setUp(self):
        self.y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        self.p = np.array([0.1, 0.2, 0.3, 0.6, 0.5, 0.7, 0.8, 0.9])

    def test_threshold_reaches_target_specificity(self):
        t = cl.threshold_for_specificity(self.y, self.p, 1.0)
        self.assertGreater(t, 0.6)
        self.assertEqual(cl.sens_spec(self.y, self.p, t)["specificity"], 1.0)

    def test_lowest_threshold_meeting_target_maximizes_sensitivity(self):
        t = cl.threshold_for_specificity(self.y, self.p, 0.75)
        self.assertEqual(cl.sens_spec(self.y, self.p, t), {"sensitivity": 1.0, "specificity": 0.75})

    def test_roc_sensitivity_at_specificity(self):
        self.assertEqual(cl.sensitivity_at_specificity(self.y, self.p, 1.0), 0.75)
        self.assertEqual(cl.sensitivity_at_specificity(self.y, self.p, 0.75), 1.0)

    def test_out_of_fold_threshold_ignores_the_evaluated_fold(self):
        folds = {0: (self.y, self.p), 1: (np.array([0, 1]), np.array([0.99, 0.999]))}
        t0 = cl.out_of_fold_threshold(folds, 0, 1.0)
        self.assertGreater(t0, 0.99)
        t1 = cl.out_of_fold_threshold(folds, 1, 1.0)
        self.assertAlmostEqual(t1, cl.threshold_for_specificity(self.y, self.p, 1.0))


class MetadataTest(unittest.TestCase):
    def test_subgroup_label(self):
        self.assertEqual(cl.metadata_subgroup({"width": 640, "height": 640, "ext": ".jpg"}), "640x640 jpg")
        self.assertEqual(cl.metadata_subgroup({"width": 512, "height": 512, "ext": ".png"}), "512x512 png")
        self.assertEqual(cl.metadata_subgroup({"width": 201, "height": 251, "ext": ".jpg"}), "other")

    def test_metadata_matrix_is_label_free(self):
        meta = [{"width": 640, "height": 640, "ext": ".jpg", "mode": "RGB"},
                {"width": 512, "height": 512, "ext": ".png", "mode": "L"}]
        X, names = cl.metadata_matrix(meta)
        self.assertEqual(X.shape[0], 2)
        self.assertFalse(any("label" in n or "Tumor" in n or "Healthy" in n for n in names))


class MaskingComparisonTest(unittest.TestCase):
    def test_paired_difference_is_masked_minus_unmasked_with_holm(self):
        import pandas as pd
        from src.compare_masking import paired_condition_tests

        keys = [(s, f) for s in (1, 2) for f in range(3)]
        un = pd.DataFrame([{"model_key": m, "seed": s, "fold": f, "f1_score": 0.98 + 0.001 * f}
                           for m in ("a", "b") for s, f in keys])
        ma = un.copy()
        ma.loc[ma.model_key == "a", "f1_score"] -= 0.05 + 0.002 * ma.loc[ma.model_key == "a", "fold"]
        res = paired_condition_tests(un, ma, ["f1_score"], n_train=3000, n_test=900).set_index("model_key")
        self.assertLess(res.loc["a", "mean_diff"], -0.05)
        self.assertEqual(res.loc["b", "mean_diff"], 0.0)
        self.assertEqual(res.loc["b", "p"], 1.0)
        self.assertGreaterEqual(res.loc["a", "p_holm"], res.loc["a", "p"])
        self.assertEqual(int(res.loc["a", "n_pairs"]), 6)


if __name__ == "__main__":
    unittest.main()
