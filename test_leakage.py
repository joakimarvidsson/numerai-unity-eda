import unittest

import duckdb

from leakage import audit_partition


class DailyAudit(unittest.TestCase):
    def setUp(self):
        self.db = duckdb.connect()
        self.addCleanup(self.db.close)

    def check_panel(self, split, expression, label="(j%5)/4.0", width=1):
        panel = self.db.sql(f"""SELECT date '2024-01-01'+i::int as date,
            't'||j AS numerai_ticker, '{split}' AS data_type,
            {label} AS target_y, NULL::double as target_empty,
            9+j AS feature_a, {expression} AS feature_b
            FROM range(9) days(i),range(25) stocks(j)""")
        return audit_partition(
            self.db, panel, split, ["feature_a", "feature_b"], ["target_empty", "target_y"], width
        )

    def test_copy_on_single_unsampled_date(self):
        for split in ("train", "validation", "test"):
            for value in ("(j%5)/4.0", "j%5", "1-(j%5)/4.0", "4-j%5"):
                with (
                    self.subTest(split=split, value=value),
                    self.assertRaisesRegex(ValueError, f"{split} on 2024-01-04: feature_b"),
                ):
                    self.check_panel(split, f"case when i=3 then {value} else j+2 end")

    def test_missing_and_partial_labels(self):
        panel = self.check_panel("test", "j+2", "case when i>0 and j>0 then j end")
        self.assertEqual(panel["observable_targets_by_date"]["2024-01-01"], 0)
        self.assertEqual(panel["observable_targets_by_date"]["2024-01-02"], 1)
        with self.assertRaisesRegex(ValueError, "target copies"):
            self.check_panel("test", "nullif(j,0)", "nullif(j,0)")

    def test_same_histogram_different_tickers(self):
        a = self.check_panel("train", "((j+1)%5)/4.0")
        self.assertEqual(a, self.check_panel("train", "((j+1)%5)/4.0", width=2))
        self.assertEqual(a["dates"], 9)

    def test_live_labels(self):
        with self.assertRaisesRegex(ValueError, "Live partition"):
            self.check_panel("live", "j+9")
        audit = self.check_panel("live", "j+9", "NULL::double")
        self.assertFalse(any(audit["observable_targets_by_date"].values()))
