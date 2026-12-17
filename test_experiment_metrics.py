import unittest
from importlib.util import find_spec
from statistics import NormalDist, correlation

if not find_spec("numpy"):
    raise unittest.SkipTest("Optional experiment requires NumPy")

import numpy as np

from experiment_metrics import corr, paired, summary


class ExperimentMetrics(unittest.TestCase):
    def test_corr_ties_and_target_centering(self):
        inv = NormalDist().inv_cdf

        def power(v):
            return np.sign(v) * abs(v) ** 1.5

        actual = corr([3, 1, 1, 7], [0, 0, 0.25, 0.75])
        expected = correlation(
            [power(inv(q)) for q in (0.625, 0.25, 0.25, 0.875)],
            [power(t) for t in (-0.25, -0.25, 0, 0.5)],
        )
        self.assertAlmostEqual(actual, expected)

    def test_bad_inputs(self):
        for values in ([], [np.nan], [0, 1], [[1, 2, 3]], [1, 1, 1]):
            with self.assertRaises(ValueError):
                corr(values, [0, 1, 2])
        with self.assertRaises(ValueError):
            paired([0, 1], [1])

    def test_summary(self):
        stats = summary([-1, 2, -1, -1, 1])
        self.assertEqual(stats["max_drawdown"], 2)
        self.assertIsNone(stats["worst_52"])
        self.assertEqual(summary([-1] * 52)["max_drawdown"], 52)
        self.assertEqual(summary([1] + [-1] * 52)["worst_52"], -1)
        self.assertIsNone(summary([1] * 52)["sharpe"])
        self.assertEqual(summary([0, 2])["sharpe"], 1)

    def test_paired_matches_explicit_resampling(self):
        x = np.arange(57)
        d = np.sin(x)
        result = paired(x + d, x)
        starts = np.random.default_rng(907).integers(0, 38, size=(2000, 3))
        indices = (starts[:, :, None] + np.arange(20)).reshape(2000, -1)[:, :57]
        lo, hi = np.quantile(d[indices].mean(axis=1), [0.025, 0.975])
        self.assertAlmostEqual(result["ci_low"], lo)
        self.assertAlmostEqual(result["ci_high"], hi)
        self.assertAlmostEqual(result["mean_delta"], d.mean())
        self.assertEqual(result["win_rate"], (d > 0).mean())
        self.assertIsNone(paired(x[:20], x[:20])["ci_low"])

    def test_circular_constant(self):
        from experiment_metrics import circular_interval

        self.assertEqual(circular_interval([1.0] * 32), (1.0, 1.0))
        with self.assertRaises(ValueError):
            circular_interval([0.0] * 20)
