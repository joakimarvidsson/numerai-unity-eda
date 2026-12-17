import io
import json
import os
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import duckdb

from unity import V6_FIELDS, analyze


class GuardTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.metadata = self.root / "features.json"
        self.sets = {"all": V6_FIELDS[1:], "signals": V6_FIELDS[3:]}
        self.write_metadata()

    def write_metadata(self) -> None:
        self.metadata.write_text(json.dumps({"targets": V6_FIELDS[:1], "feature_sets": self.sets}))

    def panels(
        self,
        test_day: int = 16,
        extra: str = "",
        ticker: str = "'t'||j",
        schema_change: bool = False,
    ) -> None:
        target, a, b, x, y = V6_FIELDS
        with duckdb.connect() as db:
            for i, name in enumerate(("train", "validation")):
                kind = "float" if i and schema_change else "double"
                db.execute(f"""copy (select date '2020-01-01' +
                    (case when d=16 then {test_day} else d end)::int as date,
                    case when d=16 then 'test' else '{name}' end as data_type,
                    {ticker} as numerai_ticker, j::float as {target}, j%5 as {a},
                    j%5 as {b}, j::{kind} as {x}, j as {y} {extra}
                    from range({8 * i},{8 + 9 * i}) dates(d), range(20) tickers(j))
                    to '{self.root / name}.parquet' (format parquet)""")

    def test_target_in_features(self) -> None:
        self.sets["all"].append(V6_FIELDS[0])
        self.write_metadata()
        with self.assertRaisesRegex(ValueError, "overlapping"):
            analyze(self.root)

    def test_unlisted_feature(self) -> None:
        self.panels(extra=",j as feature_unlisted")
        with self.assertRaisesRegex(ValueError, "metadata"):
            analyze(self.root)

    def test_schema_drift(self) -> None:
        self.panels(schema_change=True)
        with self.assertRaisesRegex(ValueError, "schemas"):
            analyze(self.root)

    def test_overlapping_test_date(self) -> None:
        self.panels(test_day=15)
        with self.assertRaisesRegex(ValueError, "Test dates"):
            analyze(self.root)

    def test_blank_ticker(self) -> None:
        self.panels(ticker="' '||j")
        with self.assertRaisesRegex(ValueError, "ticker"):
            analyze(self.root)

    def test_changed_metadata(self) -> None:
        self.panels()
        with (
            patch("unity.scan", side_effect=lambda *_: self.metadata.write_text("{}")),
            self.assertRaisesRegex(ValueError, "Metadata changed"),
        ):
            analyze(self.root)

    def test_notebook_detects_numeric_target_copy(self) -> None:
        # Both continuous fixture columns have the same values as the target.
        self.panels()
        notebook = json.loads(Path("walkthrough.ipynb").read_text())
        scope = {}
        with (
            patch.dict(os.environ, {"NUMERAI_V6_DATA": str(self.root), "NUMERAI_V6_CALENDAR": ""}),
            redirect_stdout(io.StringIO()),
            self.assertRaisesRegex(ValueError, "potential target copies"),
        ):
            try:
                for cell in notebook["cells"]:
                    if cell["cell_type"] == "code":
                        exec("".join(cell["source"]), scope)
            finally:
                if "db" in scope:
                    scope["db"].close()
