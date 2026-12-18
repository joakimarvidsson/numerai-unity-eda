import unittest
from importlib.util import find_spec
from unittest.mock import patch

if not all(find_spec(k) for k in ("numpy", "pyarrow", "lightgbm")):
    raise unittest.SkipTest("Optional LightGBM experiment stack unavailable")

import numpy as np

from compare_models import comparisons
from tree_experiment import SAMPLE, layout, predict, train_gap, training_sample


class Trees(unittest.TestCase):
    def test_fixed_weekly_sample(self):
        days = [dict(offset=0, n=300), dict(offset=300, n=250)]
        selected = training_sample(days)
        np.testing.assert_array_equal(selected, training_sample(days))
        for d, idx in zip(days, selected, strict=True):
            self.assertEqual(len(set(idx)), SAMPLE)
            self.assertTrue(d["offset"] <= min(idx) <= max(idx) < d["offset"] + d["n"])

    def test_version_and_exclusion(self):
        groups = dict(A=[0, 1], B=[0, 1, 2, 3], C=[0, 1, 4, 5], D=[0, 1, 4], E=[0, 1, 5])
        new, old, masks = layout(groups)
        self.assertEqual(new, [0, 1, 4, 5])
        self.assertEqual(old, [0, 1, 2, 3])
        self.assertEqual(masks["D"], [1, 1, 1, 0])
        x = np.random.default_rng(12).normal(size=(4000, 6)).astype("f")
        y = x[:, 0] + 2 * x[:, 4] + x[:, 5]
        with patch("tree_experiment.ROUNDS", 10):
            models, coef = train_gap(x, y, np.ones((1, len(x))), groups)
        a, b = predict(models, coef, x, groups)
        self.assertEqual(a.shape, (4000, 5))
        for j, fields in enumerate(groups.values()):
            perturbed = x.copy()
            perturbed[:, list(set(range(6)) - set(fields))] += 10
            c, d = predict(models, coef, perturbed, groups)
            np.testing.assert_array_equal(a[:, j], c[:, j])
            np.testing.assert_array_equal(b[:, j], d[:, j])

    def test_unpaired(self):
        with self.assertRaisesRegex(ValueError, "Unaligned"):
            comparisons({1: {}}, {}, {}, True)
        with self.assertRaisesRegex(ValueError, "benchmark"):
            comparisons({1: {"benchmark_corr": 0}}, {1: {"benchmark_corr": 1}}, {1: {}}, True)
