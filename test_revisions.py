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
