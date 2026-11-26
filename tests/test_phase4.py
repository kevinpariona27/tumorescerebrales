"""Phase 4: statistical tests, checked against hand-computable cases."""

import unittest

import numpy as np
from scipy import stats as sps

from src import stats as st


class HolmTest(unittest.TestCase):
    def test_step_down_adjustment_is_monotone(self):
        adj = st.holm([0.01, 0.04, 0.03])
        np.testing.assert_allclose(adj, [0.03, 0.06, 0.06])

    def test_adjusted_values_are_capped_at_one(self):
        self.assertEqual(st.holm([0.6, 0.7]).max(), 1.0)


class CorrectedTTest(unittest.TestCase):
    def test_matches_nadeau_bengio_formula(self):
        res = st.corrected_resampled_ttest([1, 2, 3, 4], n_train=80, n_test=20)
        se = np.sqrt((1 / 4 + 20 / 80) * np.var([1, 2, 3, 4], ddof=1))
        t = 2.5 / se
        self.assertAlmostEqual(res["t"], t)
        self.assertEqual(res["df"], 3)
        self.assertAlmostEqual(res["p"], 2 * sps.t.sf(t, 3))
        half = sps.t.ppf(0.975, 3) * se
        self.assertAlmostEqual(res["ci_low"], 2.5 - half)
        self.assertAlmostEqual(res["ci_high"], 2.5 + half)

    def test_correction_is_more_conservative_than_naive_t(self):
        d = [0.01, 0.02, -0.005, 0.015, 0.01]
        naive = sps.ttest_1samp(d, 0).pvalue
        self.assertGreater(st.corrected_resampled_ttest(d, 3000, 900)["p"], naive)

    def test_zero_variance(self):
        self.assertEqual(st.corrected_resampled_ttest([0, 0, 0], 10, 5)["p"], 1.0)
        self.assertEqual(st.corrected_resampled_ttest([1, 1, 1], 10, 5)["p"], 0.0)


class McNemarTest(unittest.TestCase):
    def test_exact_binomial_on_discordant_pairs(self):
        y = np.ones(10, dtype=int)
        a = np.ones(10, dtype=int)
        b = np.array([0] * 6 + [1] * 4)
        res = st.mcnemar_exact(y, a, b)
        self.assertEqual((res["only_a_correct"], res["only_b_correct"]), (6, 0))
        self.assertAlmostEqual(res["p"], 2 * 0.5 ** 6)

    def test_no_discordant_pairs(self):
        y = np.array([0, 1, 1])
        self.assertEqual(st.mcnemar_exact(y, y, y)["p"], 1.0)


class FriedmanNemenyiTest(unittest.TestCase):
    def test_ranks_and_critical_difference(self):
        rng = np.random.default_rng(0)
        scores = np.column_stack([np.full(10, 0.99), rng.uniform(0.9, 0.95, 10), rng.uniform(0.8, 0.85, 10)])
        res = st.friedman_nemenyi(scores, ["a", "b", "c"])
        np.testing.assert_allclose(res["avg_ranks"], [1.0, 2.0, 3.0])
        self.assertAlmostEqual(res["cd"], 2.343 * np.sqrt(3 * 4 / 60), places=3)
        self.assertLess(res["p"], 0.001)
        self.assertLess(res["pairwise_p"][0, 2], 0.001)
        self.assertEqual(res["pairwise_p"][0, 0], 1.0)

    def test_ties_get_average_rank(self):
        res = st.friedman_nemenyi(np.ones((4, 3)), ["a", "b", "c"])
        np.testing.assert_allclose(res["avg_ranks"], [2.0, 2.0, 2.0])


class RepeatedMeasuresAnovaTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        n, a, b = 12, 4, 3
        s = np.arange(n)[:, None, None] * 0.5
        self.y = s + 2.0 * np.arange(a)[None, :, None] + rng.normal(0, 0.1, (n, a, b))

    def test_sums_of_squares_add_up(self):
        res = st.rm_anova_two_way(self.y)
        total = ((self.y - self.y.mean()) ** 2).sum()
        self.assertAlmostEqual(sum(r["ss"] for r in res.values()), total)

    def test_detects_main_effect(self):
        res = st.rm_anova_two_way(self.y)
        self.assertLess(res["A"]["p"], 1e-6)
        self.assertGreater(res["A"]["partial_eta2"], 0.9)
        self.assertGreater(res["A"]["gg_epsilon"], 1 / 3 - 1e-9)
        self.assertLessEqual(res["A"]["gg_epsilon"], 1.0 + 1e-9)
        self.assertGreaterEqual(res["A"]["p_gg"], res["A"]["p"])

    def test_single_treatment_table_is_one_way_anova(self):
        import pandas as pd
        rng = np.random.default_rng(2)
        rows = [{"model_key": m, "treatment": "t3_full", "seed": s, "fold": f,
                 "f1_score": 0.9 + 0.01 * i + rng.normal(0, 0.002)}
                for i, m in enumerate(("a", "b", "c")) for s in (1, 2) for f in range(5)]
        table = st.anova_table(pd.DataFrame(rows), ["a", "b", "c"], ["t3_full"], "f1_score")
        self.assertEqual(table.effect.tolist(), ["model"])
        y = pd.DataFrame(rows).pivot_table(index=["seed", "fold"], columns="model_key", values="f1_score").to_numpy()
        ss_model = y.shape[0] * ((y.mean(axis=0) - y.mean()) ** 2).sum()
        ss_err = ((y - y.mean(axis=0) - y.mean(axis=1, keepdims=True) + y.mean()) ** 2).sum()
        f = (ss_model / 2) / (ss_err / (2 * (y.shape[0] - 1)))
        self.assertAlmostEqual(table.F.iloc[0], f)


class ParetoAndBootstrapTest(unittest.TestCase):
    def test_pareto_front_minimizes_latency_and_maximizes_score(self):
        mask = st.pareto_front(np.array([1, 2, 3, 0.5]), np.array([0.9, 0.95, 0.94, 0.8]))
        self.assertEqual(mask.tolist(), [True, True, False, True])

    def test_bootstrap_ci_contains_mean(self):
        x = np.array([0.95, 0.96, 0.97, 0.98, 0.99])
        lo, hi = st.bootstrap_mean_ci(x, n_boot=2000, seed=0)
        self.assertLess(lo, x.mean())
        self.assertGreater(hi, x.mean())
        self.assertGreaterEqual(lo, x.min())
        self.assertLessEqual(hi, x.max())


if __name__ == "__main__":
    unittest.main()
