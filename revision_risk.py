"""Describe revision risk without using label associations for feature selection."""

import math
import re
from itertools import batched

import duckdb


def candidates(features: list[str], changes: list[dict]) -> dict:
    """Quarantine whole columns across every split, independent of outcomes."""
    if (
        not features
        or len(set(features)) != len(features)
        or any(not re.fullmatch(r"feature_[a-zA-Z0-9_]+", f) for f in features)
    ):
        raise ValueError("Invalid feature universe")
    changed = sorted({row["column"] for row in changes})
    blockers = sorted(set(changed) - set(features))
    return {
        "quarantined": sorted(set(changed) & set(features)),
        "other_changes": blockers,
        "unchanged_candidates": [] if blockers else [f for f in features if f not in changed],
    }


def diagnostics(
    db: duckdb.DuckDBPyConnection, changes: list[dict], features: list[str], targets: list[str]
) -> list[dict]:
    """Use the aligned views created by revisions.compare, one changed column at a time."""
    if any(not re.fullmatch(r"feature_[a-zA-Z0-9_]+", k) for k in features) or any(
        not re.fullmatch(r"target(?:_[a-zA-Z0-9_]+)?", k) for k in targets
    ):
        raise ValueError("Invalid metadata")
    columns = sorted({r["column"] for r in changes} & set(features))
    result = []
    for batch in batched(columns, 16):
        numeric = [k for k in batch if k != "feature_country"]
        if not numeric:
            continue
        days = sorted({r["date"] for r in changes if r["column"] in numeric})
        projection = [f'a."{k}"::double AS old_{k}, b."{k}"::double AS new_{k}' for k in numeric]
        projection.extend(f'a."{t}"::double AS "{t}"' for t in targets)
        db.execute(
            f"""CREATE OR REPLACE TEMP TABLE revised AS
            SELECT a.date AS day, a.data_type AS split, {",".join(projection)}
            FROM baseline a JOIN candidate b USING(date,numerai_ticker)
            WHERE a.data_type IN ('train','validation') AND a.date::date IN
            (SELECT unnest(?)::date)""",
            [days],
        )
        for k in numeric:
            old, new = f"old_{k}", f"new_{k}"
            cols = [
                f"countif({old}=2)",
                f"countif({new}=2)",
                f"count(distinct {old})",
                f"count(distinct {new})",
            ]
            for t in targets:
                cols.extend(
                    [
                        f'count("{t}") FILTER (WHERE {old} IS NOT NULL AND {new} IS NOT NULL)',
                        *(
                            f'corr({x},"{t}") FILTER (WHERE {old} IS NOT NULL AND {new} IS NOT NULL)'
                            for x in [old, new, f"{new}-{old}"]
                        ),
                    ]
                )
            rows = db.execute(f"""SELECT split,day,count(*),{",".join(cols)}
                FROM revised GROUP BY 1,2 HAVING countif({old} IS DISTINCT FROM {new})>0 ORDER BY 2""").fetchall()
            for split, day, n, m1, m2, u1, u2, *stats in rows:
                associations = {}
                for t, (count, before, after, delta) in zip(
                    targets, batched(stats, 4), strict=True
                ):

                    def valid(x, count=count):
                        return x if count >= 20 and x is not None and math.isfinite(x) else None

                    associations[t] = dict(
                        observed=count, before=valid(before), after=valid(after), delta=valid(delta)
                    )
                result.append(
                    dict(
                        split=split,
                        date=str(day),
                        column=k,
                        rows=n,
                        old_midpoint=m1,
                        new_midpoint=m2,
                        old_distinct=u1,
                        new_distinct=u2,
                        associations=associations,
                    )
                )
    return result
