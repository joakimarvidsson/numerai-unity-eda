import json
import unittest

import duckdb

from labels import label_audit


class Labels(unittest.TestCase):
    def setUp(self) -> None:
        self.db = duckdb.connect()
        self.addCleanup(self.db.close)
        self.tables = {
            s: self.db.sql(f"""SELECT '{s}' AS data_type, date '2021-01-01'+d AS date,
                    x::double AS target, y::double AS target_alias, null::double AS target_empty
                    FROM (VALUES (0,0,0),(0,1,1),(1,1,null),(1,null,null),(2,null,null)) t(d,x,y)
                    """)
            for s in ("train", "validation")
        }

    def test_profile(self) -> None:
        report = label_audit(self.db, self.tables, ["target", "target_alias", "target_empty"])
        json.dumps(report, allow_nan=False)
        profile = report["train"]["target"]
        self.assertEqual(profile["observed"], 3)
        self.assertEqual(profile["missing"], 0.4)
        self.assertAlmostEqual(profile["mean"], 2 / 3)
        self.assertEqual(profile["partial_dates"], 1)
        self.assertEqual(profile["trailing_missing_dates"], 1)
        self.assertEqual(profile["last_observed_date"], "2021-01-02")
        self.assertEqual(report["validation"]["target_alias"]["alias_mismatches"], 1)
        empty = report["validation"]["target_empty"]
        self.assertIsNone(empty["mean"])
        self.assertIsNone(empty["last_observed_date"])
        self.assertEqual(empty["trailing_missing_dates"], 3)

    def test_guards(self) -> None:
        for fields in (["feature_a"], ["target", "target"], ["target_missing"]):
            with self.assertRaises(ValueError):
                label_audit(self.db, self.tables, fields)
        self.tables["validation"] = self.tables["train"]
        with self.assertRaisesRegex(ValueError, "partition"):
            label_audit(self.db, self.tables, ["target"])
