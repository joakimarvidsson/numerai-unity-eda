"""Daily cross-sectional copy checks. Never pool evidence across dates or splits."""

import re
from collections import defaultdict
from itertools import batched
from typing import Any

import duckdb


def audit_partition(
    db: duckdb.DuckDBPyConnection,
    panel: duckdb.DuckDBPyRelation,
    split: str,
    features: list[str],
    targets: list[str],
    batch_size: int = 32,
) -> dict[str, Any]:
    if split not in ("train", "validation", "test", "live") or not targets or not features:
        raise ValueError("Invalid audit partition or empty metadata")
    if any(not re.fullmatch(r"feature_[a-zA-Z0-9_]+", f) for f in features) or any(
        not re.fullmatch(r"target(?:_[a-zA-Z0-9_]+)?", t) for t in targets
    ):
        raise ValueError("Invalid audit identifiers")
    panel.create_view("audit_rows", replace=True)
    days = db.execute(
        """SELECT date::date,count(*),count(distinct numerai_ticker),
        countif(data_type IS DISTINCT FROM ? OR trim(numerai_ticker)='')
        FROM audit_rows GROUP BY 1 ORDER BY 1""",
        [split],
    ).fetchall()
    if not days or any(day is None or n != unique or invalid for day, n, unique, invalid in days):
        raise ValueError("Invalid audit dates, tickers or partition")
    numeric = [f for f in features if f != "feature_country"]

    # Hash ticker and value together. XOR is order-independent. Verify every
    # candidate row by row so collisions cannot generate a false alarm.
    def signature(expr: str) -> str:
        return f"bit_xor(hash(hash(numerai_ticker, {expr})))"

    expressions = {}
    for t in targets:
        value = f'"{t}"::double'
        expressions[t] = [value, f"4*{value}", f"1-{value}", f"4-4*{value}"]
    candidates: dict[tuple, list[str]] = defaultdict(list)
    coverage = {}
    for batch in batched(targets, 8):
        sql = ", ".join(f'count("{t}"),' + ",".join(map(signature, expressions[t])) for t in batch)
        for row in db.execute(f"SELECT date::date,{sql} FROM audit_rows GROUP BY 1").fetchall():
            day = row[0]
            entry = coverage.setdefault(str(day), {"observable": 0})
            for i, t in enumerate(batch):
                n, *keys = row[1 + i * 5 : 6 + i * 5]
                if not n:
                    continue
                entry["observable"] += 1
                for key, expr in zip(keys, expressions[t], strict=True):
                    candidates[day, key].append(expr)
    if split == "live" and candidates:
        raise ValueError("Live partition contains observed targets")
    if candidates:
        for batch in batched(numeric, batch_size):
            sql = ",".join(signature(f'"{f}"::double') for f in batch)
            for day, *keys in db.execute(
                f"SELECT date::date,{sql} FROM audit_rows GROUP BY 1"
            ).fetchall():
                for f, key in zip(batch, keys, strict=True):
                    for expr in candidates.get((day, key), []):
                        mismatches = db.execute(
                            f'''SELECT countif("{f}"::double IS DISTINCT FROM ({expr}))
                            FROM audit_rows WHERE date::date=?''',
                            [day],
                        ).fetchall()[0][0]
                        if not mismatches:
                            raise ValueError(
                                f"Review potential target copies in {split} on {day}: {f} matches {expr}"
                            )
    return {
        "dates": len(days),
        "rows": sum(r[1] for r in days),
        "numeric_features": len(numeric),
        "targets": len(targets),
        "observable_targets_by_date": {str(d): coverage[str(d)]["observable"] for d, *_ in days},
    }
