"""Target-only snapshot diagnostics. Null patterns cannot establish release dates."""

import re
from typing import Any

import duckdb


def label_audit(
    db: duckdb.DuckDBPyConnection,
    tables: dict[str, duckdb.DuckDBPyRelation],
    targets: list[str],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Profile each target separately within already partitioned history."""
    if (
        not targets
        or len(set(targets)) != len(targets)
        or any(not re.fullmatch(r"target(?:_[A-Za-z0-9_]+)?", name) for name in targets)
    ):
        raise ValueError("Invalid target metadata")
    report: dict[str, dict[str, dict[str, Any]]] = {}
    for split in ("train", "validation"):
        table = tables[split]
        columns = dict(zip(table.columns, map(str, table.types), strict=True))
        if any(
            not re.fullmatch(
                r"U?(TINYINT|SMALLINT|INTEGER|BIGINT)|FLOAT|DOUBLE|DECIMAL\(\d+,\d+\)",
                columns.get(name, ""),
            )
            for name in targets
        ):
            raise ValueError(f"Missing or nonnumeric target in {split}")
        table.create_view("label_panel", replace=True)
        if (
            "data_type" in columns
            and db.execute(
                "SELECT count(*) FROM label_panel WHERE data_type IS DISTINCT FROM ?", [split]
            ).fetchall()[0][0]
        ):
            raise ValueError(f"Unexpected partition in {split}")
        counts = ", ".join(f'count("{name}")' for name in targets)
        days = db.execute(
            f"SELECT date::date, count(*), {counts} FROM label_panel GROUP BY 1 ORDER BY 1"
        ).fetchall()
        if not days or days[-1][0] is None:
            raise ValueError("Empty or undated label panel")
        report[split] = {}
        for i, name in enumerate(targets, 2):
            col = f'"{name}"'
            mismatch = f"countif({col} IS DISTINCT FROM target)" if "target" in targets else "NULL"
            rows, n, avg, sd, low, high, errors, invalid = db.execute(f"""
                SELECT count(*), count({col}), avg({col}), stddev_pop({col}),
                       min({col})::double, max({col})::double, {mismatch},
                       countif(NOT isfinite({col}))
                FROM label_panel
            """).fetchall()[0]
            if invalid:
                raise ValueError("Nonfinite target")
            observed = [j for j, row in enumerate(days) if row[i]]
            last = observed[-1] if observed else -1
            report[split][name] = dict(
                rows=rows,
                observed=n,
                missing=(rows - n) / rows,
                mean=avg,
                stddev=sd,
                min=low,
                max=high,
                dates=len(days),
                observed_dates=len(observed),
                partial_dates=sum(0 < row[i] < row[1] for row in days),
                last_observed_date=str(days[last][0]) if observed else None,
                trailing_missing_dates=len(days) - last - 1,
                alias_mismatches=errors,
            )
    return report
