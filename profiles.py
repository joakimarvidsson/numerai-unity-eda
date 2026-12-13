"""Bounded-width, date-weighted profiles of Classic features."""

import math
import re
from itertools import batched
from statistics import fmean
from typing import Any

import duckdb

Profile = dict[str, Any]


def delta(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else b - a


def variation(a: dict[str, float], b: dict[str, float]) -> float | None:
    if not a or not b:
        return None
    return sum(abs(a.get(k, 0) - b.get(k, 0)) for k in sorted(a.keys() | b.keys())) / 2


def numeric(rows: list[tuple], binned: bool) -> Profile:
    # Each row starts with date, panel size and shared-universe size.
    counts = [sum(row[i] for row in rows) for i in (3, 5)]
    result: Profile = {"observed": counts[0], "common_observed": counts[1]}
    for offset, prefix in [(0, ""), (2, "common_")]:
        values = [row[4 + offset] / row[3 + offset] for row in rows if row[3 + offset]]
        if any(not math.isfinite(v) for v in values):
            raise ValueError("Nonfinite feature")
        result[prefix + "mean"] = fmean(values) if values else None
        result[prefix + "dates"] = len(values)
        size = 1 + offset // 2
        gaps = [1 - row[3 + offset] / row[size] for row in rows if row[size]]
        result[prefix + "missing"] = fmean(gaps) if gaps else None
    if binned:
        bins = [sum(r[i] for r in rows) for i in range(7, 12)]
        if sum(bins) != counts[0]:
            raise ValueError("Invalid bin outside 0 through 4")
        result["distribution"] = (
            {str(i): n / counts[0] for i, n in enumerate(bins)} if counts[0] else {}
        )
        result["all_central_dates"] = [str(r[0]) for r in rows if r[9] == r[1]]
    return result


def scan(
    db: duckdb.DuckDBPyConnection,
    tables: dict[str, duckdb.DuckDBPyRelation],
    features: list[str],
    signals: list[str],
    batch_size: int = 32,
) -> Profile:
    if not 1 <= batch_size <= 64:
        raise ValueError("Batch size must be between 1 and 64")
    if (
        not features
        or len(set(features)) != len(features)
        or not set(signals) <= set(features)
        or any(not re.fullmatch(r"feature_[a-zA-Z0-9_]+", f) for f in features)
    ):
        raise ValueError("Invalid feature metadata")
    families = {
        f: "categorical" if f == "feature_country" else "continuous" if f in signals else "binned"
        for f in features
    }
    result: Profile = {f: {"family": kind} for f, kind in families.items()}
    for split, table in tables.items():
        types = dict(zip(table.columns, map(str, table.types), strict=True))
        for f, kind in families.items():
            if f not in types or (
                types[f] != "VARCHAR"
                if kind == "categorical"
                else not re.fullmatch("U?(TINYINT|SMALLINT|INTEGER|BIGINT)|DOUBLE|FLOAT", types[f])
            ):
                raise ValueError(f"Missing or incompatible {kind} feature in {split}")
        table.create_view("panel_" + split, replace=True)
    db.execute("""CREATE OR REPLACE TEMP TABLE shared AS
        SELECT numerai_ticker FROM panel_train INTERSECT
        SELECT numerai_ticker FROM panel_validation""")
    common = db.execute("select count(*) from shared").fetchall()[0][0]
    for split in ("train", "validation"):
        source = f"panel_{split} p LEFT JOIN shared s USING (numerai_ticker)"
        for batch in batched([f for f in features if families[f] != "categorical"], batch_size):
            expr = ["p.date", "count(*)", "count(s.numerai_ticker)"]
            slices = {}
            for f in batch:
                c = f'p."{f}"'
                start = len(expr)
                expr.extend(
                    [
                        f"count({c})",
                        f"sum({c})",
                        f"count({c}) FILTER (WHERE s.numerai_ticker IS NOT NULL)",
                        f"sum({c}) FILTER (WHERE s.numerai_ticker IS NOT NULL)",
                    ]
                )
                if families[f] == "binned":
                    expr.extend(f"countif({c}={i})" for i in range(5))
                slices[f] = slice(start, len(expr))
            rows = db.execute(
                f"SELECT {','.join(expr)} FROM {source} GROUP BY 1 ORDER BY 1"
            ).fetchall()
            for f, span in slices.items():
                result[f][split] = numeric([r[:3] + r[span] for r in rows], families[f] == "binned")
        for f in signals:
            if families[f] != "continuous":
                continue
            result[f][split]["quartiles"] = db.execute(
                f'SELECT quantile_cont("{f}"::double, [0.25,0.5,0.75]) FROM panel_{split}'
            ).fetchall()[0][0]
        if "feature_country" in result:
            rows = db.execute(f"""SELECT p.date, feature_country,count(*),count(s.numerai_ticker)
                FROM {source} GROUP BY 1,2 ORDER BY 1,2""").fetchall()
            category: Profile = {}
            for i, prefix in [(2, ""), (3, "common_")]:
                by_day: dict[str, list[int]] = {}
                totals: dict[str, int] = {}
                for row in rows:
                    day, country = row[:2]
                    by_day.setdefault(day, [0, 0])[0] += row[i]
                    if country is None:
                        by_day[day][1] += row[i]
                    elif row[i]:
                        totals[country] = totals.get(country, 0) + row[i]
                gaps = [m / n for n, m in by_day.values() if n]
                category[prefix + "missing"] = fmean(gaps) if gaps else None
                n = sum(totals.values())
                category[prefix + "observed"] = n
                category[prefix + "distribution"] = {k: v / n for k, v in totals.items()}
            result["feature_country"][split] = category
    for record in result.values():
        a, b = record["train"], record["validation"]
        drift = {
            k: delta(a[k], b[k])
            for k in ("mean", "common_mean", "missing", "common_missing")
            if k in a
        }
        for prefix in ("", "common_"):
            key = prefix + "distribution"
            if key in a:
                drift[prefix + "total_variation"] = variation(a[key], b[key])
        record["change"] = drift
    return {"common_tickers": common, "features": result}
