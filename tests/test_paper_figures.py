"""Paper figure helpers: ragged training curves, pooled confusion, subgroup counts, patient ensemble."""

import unittest

import numpy as np
import pandas as pd

from src import paper_figures as pf


class HelperTest(unittest.TestCase):
    def test_mean_curves_handles_early_stopping(self):
        mean, std, n = pf.mean_curves([[1.0, 2.0, 3.0], [3.0, 4.0]])
        self.assertEqual(mean.tolist(), [2.0, 3.0, 3.0])
        self.assertEqual(std.tolist(), [1.0, 1.0, 0.0])
        self.assertEqual(n.tolist(), [2, 2, 1])

    def test_pooled_confusion_sums_runs_rows_true_cols_pred(self):
        ys = [np.array([0, 0, 1, 1]), np.array([1, 0])]
        ps = [np.array([0.1, 0.7, 0.9, 0.2]), np.array([0.6, 0.4])]
        self.assertEqual(pf.pooled_confusion(ys, ps).tolist(), [[2, 1], [1, 2]])

    def test_subgroup_counts_by_class(self):
        meta = pd.DataFrame({"path": ["Healthy/a.jpg", "Tumor/b.jpg", "Tumor/c.png", "Healthy/d.png"],
                             "width": [640, 640, 512, 300], "height": [640, 640, 512, 300],
                             "ext": [".jpg", ".jpg", ".png", ".png"], "mode": ["RGB"] * 4})
        counts = pf.subgroup_counts(meta)
        self.assertEqual(counts.loc["640x640 jpg"].tolist(), [1, 1])
        self.assertEqual(counts.loc["512x512 png"].tolist(), [0, 1])
        self.assertEqual(counts.loc["other"].tolist(), [1, 0])
        self.assertEqual(list(counts.columns), ["Healthy", "Tumor"])

    def test_patient_ensemble_averages_seeds(self):
        scores = pd.DataFrame({"model_key": ["m"] * 4, "seed": [1, 2, 1, 2], "patient": ["a", "a", "b", "b"],
                               "group": ["g1", "g1", "g2", "g2"], "label": [1, 1, 0, 0],
                               "top3": [0.2, 0.4, 0.9, 0.7]})
        out = pf.patient_ensemble(scores).set_index("patient")
        self.assertAlmostEqual(out.loc["a", "score"], 0.3)
        self.assertAlmostEqual(out.loc["b", "score"], 0.8)
        self.assertEqual(out.loc["b", "group"], "g2")


if __name__ == "__main__":
    unittest.main()
