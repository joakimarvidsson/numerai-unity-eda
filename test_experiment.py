import unittest
from datetime import date, timedelta
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

if not find_spec("pyarrow") or not find_spec("numpy"):
    raise unittest.SkipTest("Optional experiment requires PyArrow and NumPy")

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from experiment import FOLDS, GAPS, TARGET, cutoff, design, fit, panels
from experiment_metrics import corr
from score_experiment import aligned, score


class Experiment(unittest.TestCase):
    def test_groups(self):
        changed = [f"feature_agility_{i}" for i in range(3)] + [
            f"feature_constitution_{i}" for i in range(12)
        ]
        groups = design(["feature_base"], changed)
        self.assertEqual(list(map(len, groups.values())), [1, 16, 16, 4, 13])
        self.assertEqual(set(groups["D"]) | set(groups["E"]), set(groups["C"]))
        self.assertEqual(set(groups["B"]) & set(groups["C"]), set(groups["A"]))
        with self.assertRaises(ValueError):
            design(changed, changed)

    def test_embargo(self):
        for start, _end in FOLDS:
            for gap in GAPS:
                self.assertEqual(cutoff(start, gap) + timedelta(weeks=gap), date(start, 1, 1))

    def test_omitted_features(self):
        gram = np.eye(3)
        weights = fit(gram, np.array([1.0, 2.0, 100.0]), 1, dict(A=[0], B=[0, 1]))
        np.testing.assert_allclose(weights, [[0.5, 0.5], [0, 1], [0, 0]])

    def test_keys_and_scores(self):
        self.assertEqual(aligned(np.array(["b", "a"]), np.array(["a", "b"])).tolist(), [1, 0])
        with self.assertRaises(ValueError):
            aligned(np.array(["a", "b"]), np.array(["a", "a"]))
        pred = np.array([1.0, 1.0, 2.0, 3.0, 5.0, 6.0])
        y = np.array([0.0, 1.0, 0.0, 0.5, 0.25, 0.75])
        scores, neutral = score(pred[:, None], y, np.ones((len(y), 1)))
        self.assertAlmostEqual(scores[0], corr(pred, y))
        self.assertTrue(np.isfinite(neutral[0]))

    def test_test_rows_excluded(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, days, types in [
                ("train", ["2010-01-01"], ["train"]),
                ("validation", ["2019-01-04", "2020-01-03"], ["validation", "test"]),
            ]:
                pq.write_table(
                    pa.table(
                        dict(
                            date=days,
                            data_type=types,
                            numerai_ticker=["A"] * len(days),
                            **{TARGET: [0.5] * len(days)},
                        )
                    ),
                    root / f"{name}.parquet",
                )
            self.assertEqual(
                [str(d) for d, _ in panels([root, root], [], [])], ["2010-01-01", "2019-01-04"]
            )

    def test_missing_prediction_dates(self):
        from score_experiment import check_dates

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split, days, kinds in [
                ("train", ["2013-01-04"], ["train"]),
                (
                    "validation",
                    ["2025-01-03", "2025-01-10", "2025-01-17"],
                    ["validation", "validation", "test"],
                ),
            ]:
                pq.write_table(
                    pa.table({"date": days, "data_type": kinds}), root / f"{split}.parquet"
                )
            check_dates(root, ["2013-01-04"], False)
            check_dates(root, ["2025-01-03", "2025-01-10"], True)
            with self.assertRaisesRegex(ValueError, "prediction dates"):
                check_dates(root, ["2025-01-10"], True)
