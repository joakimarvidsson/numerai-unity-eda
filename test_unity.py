import csv
import json
import os
import random
import unittest
from collections.abc import Iterator
from contextlib import chdir
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import duckdb

from unity import V6_FIELDS, Row, analyze, interval, main, projection, ranks, rho, summarize

FIRST = date(2022, 1, 7)
SPLIT = FIRST + timedelta(weeks=8)
END = SPLIT + timedelta(weeks=8)
FIELDS = ["target_y", "feature_x", "feature_y", "feature_a", "feature_b"]


def synthetic() -> Iterator[Row]:
    rng = random.Random(709)
    latent = [rng.gauss(0, 1) for _ in range(400)]
    for i in range(72):
        day = date(2022, 1, 7) + timedelta(weeks=i)
        shock = i >= 40
        start = 2 * i + (i - 40 if shock else 0)
        for j in range(start, start + (105 if shock else 120)):
            raw = latent[j] + rng.gauss(0, 0.35)
            label = 0.5 if i < 70 else None
            b = float((j + i // 4) % 5)
            a = None if rng.random() < (0.16 if shock else 0.03) else raw + (0.65 if shock else 0)
            yield (
                day,
                f"sim{j}",
                label,
                b,
                (b if j % 3 else float(j % 5)),
                a,
                raw + rng.gauss(0, 0.6),
            )


class Panel(unittest.TestCase):
    def test_ranks(self) -> None:
        self.assertEqual(ranks([9.0, 1.0, 1.0, 7.0]), [4.0, 1.5, 1.5, 3.0])
        self.assertAlmostEqual(rho([1.0, 2.0] * 10, [8.0, 7.0] * 10) or 0, -1)
        self.assertIsNone(rho([2.0] * 30, [1.0] * 30))
        self.assertIsNone(rho([1.0] * 19, [None] * 19))
        self.assertIsNone(interval([1.0] * 15))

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
                main()
            results = next(Path(".private").glob("*/summary.json"))
            data = json.loads(results.read_text())
            self.assertEqual(data["validation"]["rows"], 192)
            self.assertNotEqual(data["train"]["sha256"], data["validation"]["sha256"])
            for f in results.parent.iterdir():
                for token in ("private_1", "feature_a", "target_y", scratch):
                    self.assertNotIn(token, f.read_text())

            (results.parent / "report.md").write_text("edited")
            with patch("sys.argv", args), self.assertRaisesRegex(FileExistsError, "differs"):
                main()

    def test_classic(self) -> None:
        notebook = json.loads(Path("walkthrough.ipynb").read_text())
        target, a, b, x, y = V6_FIELDS
        with TemporaryDirectory() as folder, chdir(folder), duckdb.connect() as db:
            metadata = Path("features.json")
            meta = {"targets": [target], "feature_sets": {"all": [a, b, x, y], "signals": [x, y]}}
            metadata.write_text(json.dumps(meta))
            for offset, name in enumerate(("train", "validation")):
                db.execute(f"""copy (select
                    (date '2022-01-07'+cast((i+8*{offset})*7 as int))::varchar as date,
                    case when i=8 then 'test' else '{name}' end as data_type,
                    'ticker_'||j as numerai_ticker,0.5 as unused,0.5::float as {target},
                    (j%5)::tinyint as {a},(j%5)::tinyint as {b},j::float as {x},
                    case when j>2 then j::float end as {y}
                    from range({8 + offset}) t(i), range(24) u(j))
                    to '{name}.parquet' (format parquet)""")
            with patch("sys.argv", ["unity.py", "classic", "--data", "."]):
                main()
            data = json.loads(next(Path(".private").glob("*/summary.json")).read_text())
            output = next(Path(".private").iterdir())
            with (output / "features.csv").open() as file:
                profiles = list(csv.DictReader(file))
            self.assertEqual([r["feature"] for r in profiles], V6_FIELDS[1:])
            self.assertEqual(float(profiles[-1]["validation_missing"]), 3 / 24)
            self.assertIn("No publication calendar", (output / "report.html").read_text())
            self.assertEqual(data["excluded_test_rows"], 24)
            self.assertEqual(data["validation"]["rows"], 192)
            self.assertEqual(data["boundary"], str(SPLIT))
            self.assertEqual(data["as_of"], str(END - timedelta(weeks=1)))
            self.assertEqual(data["fields"], V6_FIELDS)
            self.assertAlmostEqual(sum(data["train"]["binned_share"]), 1)
            self.assertAlmostEqual(data["validation"]["metrics"]["missing"]["mean"], 3 / 48)
            scope = {}
            with patch.dict(os.environ, {"NUMERAI_V6_DATA": folder, "NUMERAI_V6_CALENDAR": ""}):
                for cell in notebook["cells"]:
                    if cell["cell_type"] == "code":
                        exec("".join(cell["source"]), scope)
            self.assertEqual(scope["summary"], data)
            self.assertEqual(data["train"]["unknown_timing"], 192)
            self.assertEqual(data["validation"]["observed_labels"], 192)
            self.assertEqual(data["train"]["eligible"], 0)
            calendar = Path("dates.json")
            calendar.write_text(
                json.dumps(
                    {
                        "target": target,
                        "source": "Test release log",
                        "sha256": {s: data[s]["sha256"] for s in ("train", "validation")},
                        "available_on": {str(FIRST): str(SPLIT), str(SPLIT): data["as_of"]},
                    }
                )
            )
            timed = analyze(Path("."), calendar_path=calendar)
            self.assertEqual(timed["train"]["eligible"], 0)
            self.assertEqual(timed["train"]["unknown_timing"], 168)
            self.assertEqual(timed["validation"]["observed_eligible"], 24)
            self.assertEqual(timed["validation"]["unknown_timing"], 168)
            with patch.dict(os.environ, {"NUMERAI_V6_PIN": str(output / "summary.json")}):
                self.assertEqual(analyze(Path(".")), data)
                metadata.write_text(json.dumps(meta, indent=2))
                with self.assertRaisesRegex(ValueError, "pinned"):
                    analyze(Path("."))
            metadata.unlink()
            with self.assertRaises(FileNotFoundError):
                analyze(Path("."))
            metadata.write_text(json.dumps({**meta, "targets": []}))
            with self.assertRaisesRegex(ValueError, "families"):
                analyze(Path("."))

            metadata.write_text(json.dumps(meta))
            Path("train.parquet").replace("validation.parquet")
            db.execute("copy (select 1 as x) to 'train.parquet' (format parquet)")
            with self.assertRaisesRegex(ValueError, "requires data_type"):
                analyze(Path("."))

    def test_no_notebook_outputs(self) -> None:
        notebook = json.loads(Path("walkthrough.ipynb").read_text())
        self.assertEqual(notebook["metadata"], {})
        for cell in notebook["cells"]:
            self.assertFalse(cell.get("outputs"))
            self.assertFalse(cell["metadata"])
            self.assertIsNone(cell.get("execution_count"))
