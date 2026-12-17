import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from revisions import compare


class Revisions(unittest.TestCase):
    def test_revision_and_key_checks(self):
        with TemporaryDirectory() as tmp, duckdb.connect() as db:

            def snapshot(name, feature, key="i", limit=3):
                p = Path(tmp) / f"{name}.parquet"
                db.execute(f"""copy (select 'train' data_type,date '2020-01-01' as date,
                    ({key})::varchar as numerai_ticker, ({feature})::int as feature_x
                    from range({limit}) t(i)) to '{p}' (format parquet)""")
                return p

            a = snapshot("original", "i")
            self.assertEqual(compare(db, a, a), [])
            diff = compare(db, a, snapshot("revised", "nullif(i,1)"))
            self.assertEqual(
                diff, [dict(split="train", date="2020-01-01", column="feature_x", changed_cells=1)]
            )
            with self.assertRaisesRegex(ValueError, "membership"):
                compare(db, a, snapshot("missing", "i", limit=2))
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                compare(db, a, snapshot("duplicate", "i", key="1"))

    def test_quarantine(self):
        from revision_risk import candidates

        features = ["feature_a", "feature_b"]
        changes = [{"column": "feature_b", "split": "validation"}]
        self.assertEqual(candidates(features, changes)["unchanged_candidates"], ["feature_a"])
        self.assertFalse(candidates(features, [{"column": "target"}])["unchanged_candidates"])
        with self.assertRaises(ValueError):
            candidates(["target"], [])

    def test_changed_constant_and_future_label(self):
        from revision_risk import diagnostics

        with duckdb.connect() as db:
            for side, col in [("baseline", "2"), ("candidate", "i%5")]:
                db.sql(f"""select date '2020-01-01' as date, 'train' as data_type,
                i as numerai_ticker,{col} as feature_x,(i%5)/4 as target_y from range(25) t(i)""").create_view(
                    side
                )
            record = diagnostics(
                db, [dict(column="feature_x", date="2020-01-01")], ["feature_x"], ["target_y"]
            )[0]
            self.assertEqual(record["old_midpoint"], 25)
            scores = record["associations"]["target_y"]
            self.assertIsNone(scores["before"])
            self.assertAlmostEqual(scores["delta"], 1)

    def test_pinned_selection(self):
        import json

        from revision_risk import candidates
        from revisions import guarded_features, sha

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            features = ["feature_one", "feature_two"]
            (folder / "features.json").write_text(json.dumps({"feature_sets": {"all": features}}))
            for name in ["train", "validation"]:
                (folder / f"{name}.parquet").write_bytes(b"fixture")
            diff = [{"column": "feature_two"}]
            report: dict = dict(
                hashes=[{f.name: sha(f) for f in folder.iterdir()}],
                changes=diff,
                risk=candidates(features, diff),
            )
            self.assertEqual(guarded_features(folder, report), ["feature_one"])
            report["risk"]["unchanged_candidates"].append("feature_two")
            with self.assertRaisesRegex(ValueError, "inconsistent"):
                guarded_features(folder, report)
            (folder / "train.parquet").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Snapshot"):
                guarded_features(folder, report)
