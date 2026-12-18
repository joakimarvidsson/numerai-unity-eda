import unittest
from datetime import timedelta
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

if not all(find_spec(k) for k in ("numpy", "pyarrow", "lightgbm")):
    raise unittest.SkipTest("Optional LightGBM experiment stack unavailable")

import lightgbm as lgb
import numpy as np

from nested import GAP, SETTINGS, YEARS, cutoff, fit, prefix, select, window


class Nested(unittest.TestCase):
    def test_no_current_or_future_selection(self):
        for start in YEARS[2:]:
            past = {y: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0] for y in YEARS if y < start}
            selected, years, scores = select(past, start)
            self.assertEqual(selected, (7, 16))
            self.assertEqual(years, list(YEARS[YEARS.index(start) - 2 : YEARS.index(start)]))
            self.assertEqual(select({**past, start: [0, 99, 99, 99, 99, 99]}, start)[0], selected)
            self.assertLess(max(years), start)
            self.assertEqual(len(scores), 6)

    def test_strict_gap(self):
        for y in YEARS:
            bound = cutoff(y, GAP)
            days = [{"day": str(bound + timedelta(days=i))} for i in [-1, 0, 1]]
            self.assertEqual(window(days, y), days[:1])

    def test_full_rows_and_weighting(self):
        self.assertEqual(SETTINGS["bagging_fraction"], 1.0)
        self.assertEqual(SETTINGS["bagging_freq"], 0)
        rng = np.random.default_rng(71)
        x = rng.normal(size=(9000, 12)).astype("f")
        y = x[:, 0] + x[:, 10]
        days = [
            dict(day="2010-01-01", offset=0, n=2000),
            dict(day="2011-01-01", offset=2000, n=4000),
            dict(day="2013-01-01", offset=6000, n=3000),
        ]
        with TemporaryDirectory() as folder:
            path = str(Path(folder) / "data.bin")
            ref = lgb.Dataset(x[:2000, :8].copy(), label=y[:2000], params=SETTINGS).construct()
            lgb.Dataset(
                x[:, :8].copy(), label=y, reference=ref, params=SETTINGS
            ).construct().save_binary(path)
            ds = lgb.Dataset(path, params=SETTINGS).construct()
            d = prefix(ds, x, days, 2013, [10, 11])
            self.assertEqual(d.num_data(), 6000)
            np.testing.assert_array_equal(d.get_label(), y[:6000])
            self.assertAlmostEqual(d.get_weight()[:2000].sum(), d.get_weight()[2000:].sum())
            m = fit(d, [1] * 8 + [0, 0], 7, 16)
            self.assertEqual(m.feature_importance()[-2:].sum(), 0)

    def test_permitted_extra_feature_can_split(self):
        rng = np.random.default_rng(100)
        x = rng.normal(size=(9000, 12)).astype("f")
        ds = lgb.Dataset(x[:, :8].copy(), label=x[:, 10], params=SETTINGS).construct()
        days = [
            dict(day="2010-01-01", offset=0, n=6000),
            dict(day="2013-01-01", offset=6000, n=3000),
        ]
        data = prefix(ds, x, days, 2013, [10, 11])
        model = fit(data, [1] * 9 + [0], 7, 48)
        self.assertGreater(model.feature_importance()[8], 0)
        self.assertEqual(model.feature_importance()[9], 0)

    def test_tie_and_incomplete_history(self):
        tied = {2009: [0.0] * 6, 2011: [0.0] * 6}
        self.assertEqual(select(tied, 2013)[0], (7, 16))
        tied[2009][3] = np.nan
        with self.assertRaisesRegex(ValueError, "Missing inner"):
            select(tied, 2013)

    def test_reference_must_match(self):
        from nested import check_reference

        fold = dict(start=2013, gap=20, train_dates=20, last_train="2012-01-01")
        ref = dict(hashes=["baseline", "candidate"], fits=[fold])
        check_reference(ref, ref)
        with self.assertRaisesRegex(ValueError, "snapshot"):
            check_reference(dict(ref, hashes=["unrelated"]), ref)
        with self.assertRaisesRegex(ValueError, "window"):
            check_reference(dict(ref, fits=[dict(fold, train_dates=21)]), ref)
