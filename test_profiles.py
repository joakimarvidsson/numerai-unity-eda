import json
import os
import unittest
from pathlib import Path

import duckdb

from profiles import scan
from unity import analyze


class Profiles(unittest.TestCase):
    def setUp(self) -> None:
        self.db = duckdb.connect()
        self.addCleanup(self.db.close)
        self.tables = {}
        for i, split in enumerate(("train", "validation")):
            self.tables[split] = self.db.sql(f"""
                select d as date, (j+{i})::varchar as numerai_ticker,
                    case when d=1 then 2 else j end as feature_bin,
                    j+{i} as feature_pos, -(j+{i}) as feature_neg,
                    null::float as feature_empty,
                    case when j=1 then 'US' else 'GB' end as feature_country
                from range(1,3) days(d), range(3) tickers(j)""")
        self.signals = ["feature_pos", "feature_neg", "feature_empty", "feature_country"]
        self.fields = ["feature_bin", *self.signals]

    def test_opposite_shifts_and_changing_membership(self) -> None:
        report = scan(self.db, self.tables, self.fields, self.signals)
        self.assertEqual(report["common_tickers"], 2)
        f = report["features"]
        self.assertEqual(f["feature_pos"]["change"]["mean"], 1)
        self.assertEqual(f["feature_neg"]["change"]["mean"], -1)
        self.assertEqual(f["feature_pos"]["change"]["common_mean"], 0)
        self.assertEqual(f["feature_pos"]["train"]["quartiles"], [0.25, 1, 1.75])
        self.assertEqual(f["feature_empty"]["train"]["missing"], 1)
        self.assertIsNone(f["feature_empty"]["change"]["mean"])
        self.assertIsNone(f["feature_empty"]["train"]["quartiles"])
        self.assertEqual(f["feature_bin"]["train"]["all_central_dates"], ["1"])
        self.assertAlmostEqual(f["feature_country"]["validation"]["distribution"]["US"], 1 / 3)
        self.assertEqual(f["feature_country"]["change"]["total_variation"], 0)
        self.assertEqual(report, scan(self.db, self.tables, self.fields, self.signals, 1))

    def test_disjoint_tickers(self) -> None:
        self.tables["validation"] = self.tables["validation"].project(
            "* replace ('v'||numerai_ticker as numerai_ticker)"
        )
        report = scan(self.db, self.tables, self.fields, self.signals)
        self.assertEqual(report["common_tickers"], 0)
        for record in report["features"].values():
            self.assertIsNone(record["change"]["common_missing"])

    def test_invalid_inputs(self) -> None:
        for width in (0, 65):
            with self.assertRaisesRegex(ValueError, "Batch"):
                scan(self.db, self.tables, self.fields, self.signals, width)
        with self.assertRaisesRegex(ValueError, "incompatible"):
            scan(self.db, self.tables, self.fields + ["feature_missing"], self.signals)
        with self.assertRaisesRegex(ValueError, "Invalid bin"):
            scan(self.db, self.tables, self.fields, [f for f in self.signals if f != "feature_neg"])


@unittest.skipUnless(os.getenv("UNITY_TEST_DATA"), "set UNITY_TEST_DATA to a Classic v6.0 snapshot")
class Snapshot(unittest.TestCase):
    def test_full_snapshot(self) -> None:
        folder = Path(os.environ["UNITY_TEST_DATA"]).expanduser()
        data = analyze(folder)
        metadata = json.loads((folder / "features.json").read_text())
        self.assertEqual(set(data["features"]), set(metadata["feature_sets"]["all"]))
        with duckdb.connect() as db:
            for split in ("train", "validation"):
                t = db.read_parquet(str(folder / f"{split}.parquet")).filter(f"data_type='{split}'")
                n, labels = t.aggregate("count(*),count(target_raw_return_20)").fetchall()[0]
                self.assertEqual(n, data[split]["rows"])
                self.assertEqual(n, data[split]["unknown_timing"])
                self.assertEqual(labels, data[split]["observed_labels"])
                for name in ("feature_intelligence_1", "feature_beta_factor"):
                    ref = (
                        t.aggregate(f"date,avg({name}) as av, count({name}) as n, count(*) as tot")
                        .aggregate("avg(av), avg(1-n/tot), sum(n)")
                        .fetchall()[0]
                    )
                    profile = data["features"][name][split]
                    self.assertAlmostEqual(ref[0], profile["mean"])
                    self.assertAlmostEqual(ref[1], profile["missing"])
                    self.assertEqual(ref[2], profile["observed"])
