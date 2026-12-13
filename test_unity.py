import json
import unittest
from contextlib import chdir
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import duckdb

from unity import demo, interval, main, projection, ranks, render, rho, summarize, synthetic

FIRST = date(2022, 1, 7)
SPLIT = FIRST + timedelta(weeks=8)
END = SPLIT + timedelta(weeks=8)
FIELDS = ["target_y", "feature_x", "feature_y", "feature_a", "feature_b"]


class Panel(unittest.TestCase):
    def test_ranks(self) -> None:
        self.assertEqual(ranks([9.0, 1.0, 1.0, 7.0]), [4.0, 1.5, 1.5, 3.0])
        self.assertAlmostEqual(rho([1.0, 2.0] * 10, [8.0, 7.0] * 10) or 0, -1)
        self.assertIsNone(rho([2.0] * 30, [1.0] * 30))
        self.assertIsNone(rho([1.0] * 19, [None] * 19))
        self.assertIsNone(interval([1.0] * 15))

    def test_reproducible_demo(self) -> None:
        result = demo()
        self.assertEqual(result["drift"]["binned_total_variation"], 0)
        self.assertGreater(result["validation"]["metrics"]["missing"]["mean"], 0.07)
        with TemporaryDirectory() as folder:
            render(result, Path(folder))
            for file in Path(folder).iterdir():
                self.assertEqual(file.read_bytes(), (Path("demo") / file.name).read_bytes())
                self.assertNotIn("sim100", file.read_text())

    def test_reject_duplicate(self) -> None:
        row = next(synthetic())
        with self.assertRaisesRegex(ValueError, "duplicate"):
            summarize([row, row], "train", SPLIT, END, 1, 0)

    def test_small_panel(self) -> None:
        with self.assertRaisesRegex(ValueError, "Too few rows"):
            summarize([next(synthetic())], "train", SPLIT, END, 1, 0)
        with self.assertRaisesRegex(ValueError, "Too few dates"):
            summarize(list(synthetic())[:120], "train", SPLIT, END, 1, 0)

    def test_windows(self) -> None:
        panel = list(synthetic())
        with self.assertRaisesRegex(ValueError, "outside"):
            summarize(panel, "train", SPLIT, END, 7, 0)
        with self.assertRaisesRegex(ValueError, "calendar"):
            summarize(panel, "train", SPLIT, END, 7, -1)
        train = summarize([row for row in panel if row[0] < SPLIT], "train", SPLIT, END, 7, 7)
        valid = summarize(
            [row for row in panel if SPLIT <= row[0] <= END], "validation", SPLIT, END, 7, 7
        )
        self.assertEqual(train["eligible"], 6 * 120)
        self.assertEqual(valid["eligible"], 7 * 120)
        self.assertEqual(valid["metrics"]["turnover"]["dates"], 8)

    def test_local_projection(self) -> None:
        with TemporaryDirectory() as scratch, chdir(scratch):
            with duckdb.connect() as db:
                for i, name in enumerate(("train", "validation")):
                    db.execute(f"""copy (select date '2022-01-07'+cast((i+8*{i})*7 as int) as date,
                      'private_'||j as numerai_ticker,0.5::double as target_y,
                      j%5 as feature_x,j%5 as feature_y,j as feature_a,
                      case when j>2 then j else null end as feature_b
                      from range(8) t(i), range(24) u(j)) to '{name}.parquet' (format parquet)""")
                with self.assertRaisesRegex(ValueError, "missing"):
                    list(projection(db, Path("train.parquet"), FIELDS[:4] + ["feature_missing"]))
                with self.assertRaisesRegex(ValueError, "distinct"):
                    list(projection(db, Path("train.parquet"), FIELDS[:4] + ["feature_a"]))
                with self.assertRaisesRegex(ValueError, "Expected"):
                    list(projection(db, Path("train.parquet"), FIELDS[:4] + ["target_2"]))
            args = [
                "unity.py",
                "local",
                "--data",
                ".",
                "--target",
                FIELDS[0],
                "--binned",
                *FIELDS[1:3],
                "--continuous",
                *FIELDS[3:],
                "--boundary",
                str(SPLIT),
                "--as-of",
                str(END),
                "--horizon-days",
                "7",
                "--embargo-days",
                "0",
            ]
            with patch("sys.argv", args):
                main()
                with self.assertRaises(FileExistsError):
                    main()
            results = next(Path(".private").glob("*/summary.json"))
            data = json.loads(results.read_text())
            self.assertEqual(data["validation"]["rows"], 192)
            self.assertNotEqual(data["train"]["sha256"], data["validation"]["sha256"])
            for f in results.parent.iterdir():
                for token in ("private_1", "feature_a", "target_y", scratch):
                    self.assertNotIn(token, f.read_text())

    def test_no_notebook_outputs(self) -> None:
        notebook = json.loads(Path("walkthrough.ipynb").read_text())
        self.assertEqual(notebook["metadata"], {})
        for cell in notebook["cells"]:
            self.assertFalse(cell.get("outputs"))
            self.assertFalse(cell["metadata"])
            self.assertIsNone(cell.get("execution_count"))
