"""Latency confidence intervals: round-level bootstrap, paired differences, Pareto frequency."""

import unittest

import numpy as np
import pandas as pd

from src import latency_ci as lc


def _times(medians, rounds=30, per_round=10, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for m, med in medians.items():
        for r in range(rounds):
            for t in rng.normal(med, 0.05, per_round):
                rows.append({"model_key": m, "round": r, "ms": t})
    return pd.DataFrame(rows)


class LatencyCiTest(unittest.TestCase):
    def test_round_medians_one_per_model_and_round(self):
        rm = lc.round_medians(_times({"a": 2.0, "b": 3.0}, rounds=4))
        self.assertEqual(rm.shape, (4, 2))
        self.assertAlmostEqual(rm["a"].mean(), 2.0, delta=0.05)

    def test_bootstrap_ci_brackets_median_and_is_tight(self):
        rm = lc.round_medians(_times({"a": 2.0}))
        ci = lc.bootstrap_ci(rm["a"].to_numpy(), np.median, n_boot=500, seed=0)
        self.assertLess(ci["ci_low"], ci["value"])
        self.assertLess(ci["value"], ci["ci_high"])
        self.assertLess(ci["ci_high"], 2.1)

    def test_paired_difference_sign(self):
        rm = lc.round_medians(_times({"a": 2.0, "b": 3.0}))
        ci = lc.paired_difference_ci(rm, "a", "b", n_boot=500, seed=0)
        self.assertAlmostEqual(ci["value"], -1.0, delta=0.05)
        self.assertLess(ci["ci_high"], 0)

    def test_pareto_frequency(self):
        rm = lc.round_medians(_times({"fast": 1.0, "slow_good": 3.0, "slow_bad": 3.5}))
        f1 = {"fast": np.full(15, 0.95), "slow_good": np.full(15, 0.99), "slow_bad": np.full(15, 0.90)}
        freq = lc.pareto_frequency(rm, f1, n_boot=200, seed=0)
        self.assertEqual(freq["fast"], 1.0)
        self.assertEqual(freq["slow_good"], 1.0)
        self.assertEqual(freq["slow_bad"], 0.0)


if __name__ == "__main__":
    unittest.main()
