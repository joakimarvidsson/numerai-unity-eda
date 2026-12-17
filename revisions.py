"""Compare two Classic snapshots without exporting tickers or raw values."""

import argparse
import json
from itertools import batched
from pathlib import Path

import duckdb

from revision_risk import candidates, diagnostics
from unity import sha


def compare(db: duckdb.DuckDBPyConnection, left: Path, right: Path) -> list[dict]:
    """Compare aligned columns, screening by date before confirming exact differences."""
    for side, path in zip(("baseline", "candidate"), (left, right), strict=True):
        t = db.read_parquet(str(path.resolve(strict=True)))
        schema = dict(zip(t.columns, map(str, t.types), strict=True))
        if side == "baseline":
            original = schema
        elif schema != original:
            raise ValueError("Snapshot schema mismatch")
        t.create_view(side, replace=True)
        if db.execute(f"""SELECT 1 FROM {side} GROUP BY date,numerai_ticker
            HAVING count(*)>1 OR date IS NULL OR numerai_ticker IS NULL LIMIT 1""").fetchall():
            raise ValueError("Duplicate or missing snapshot keys")
    if db.execute("""SELECT 1 FROM baseline a FULL JOIN candidate b USING(date,numerai_ticker)
        WHERE a.numerai_ticker IS NULL OR b.numerai_ticker IS NULL
        OR a.data_type IS DISTINCT FROM b.data_type LIMIT 1""").fetchall():
        raise ValueError("Snapshot membership or split changed")
    differences = []
    names = [c for c in original if c not in ("date", "numerai_ticker", "data_type")]
    if any(not c.isascii() or not c.isidentifier() for c in names):
        raise ValueError("Unexpected column identifier")
    for batch in batched(names, 32):
        expr = ",".join(f'bit_xor(hash(hash(numerai_ticker,"{k}")))' for k in batch)
        query = f"SELECT date,{expr} FROM {{}} GROUP BY date ORDER BY date"
        a, b = [db.execute(query.format(side)).fetchall() for side in ("baseline", "candidate")]
        changed = {
            k
            for x, y in zip(a, b, strict=True)
            for k, v, w in zip(batch, x[1:], y[1:], strict=True)
            if v != w
        }
        if changed:
            cols = sorted(changed)
            tests = ",".join(f'countif(a."{k}" IS DISTINCT FROM b."{k}")' for k in cols)
            rows = db.execute(f"""SELECT a.data_type,a.date,{tests} FROM baseline a
                JOIN candidate b USING(date,numerai_ticker) GROUP BY 1,2 ORDER BY 1,2""").fetchall()
            for split, day, *counts in rows:
                for name, count in zip(cols, counts, strict=True):
                    if count:
                        differences.append(
                            dict(split=split, date=str(day), column=name, changed_cells=count)
                        )
    return differences


def guarded_features(folder: Path, report: dict) -> list[str]:
    """Rebuild the selection from a trusted comparison and a matching local snapshot."""
    names = ["features.json", "train.parquet", "validation.parquet"]
    if (folder / "live.parquet").exists():
        names.append("live.parquet")
    fingerprints = {name: sha(folder / name) for name in names}
    if fingerprints not in report["hashes"]:
        raise ValueError("Snapshot does not match revision report")
    metadata = json.loads((folder / "features.json").read_bytes())
    selection = candidates(metadata["feature_sets"]["all"], report["changes"])
    if selection != report["risk"] or not selection["unchanged_candidates"]:
        raise ValueError("Blocked or inconsistent revision selection")
    return selection["unchanged_candidates"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    roots = (args.baseline, args.candidate)
    files = ["features.json", "train.parquet", "validation.parquet"]
    if any((root / "live.parquet").exists() for root in roots):
        files.append("live.parquet")

    def hashes():
        return [{name: sha(root / name) for name in files} for root in roots]

    before = hashes()
    if before[0]["features.json"] != before[1]["features.json"]:
        raise ValueError("Metadata changed")
    metadata = json.loads((roots[0] / "features.json").read_bytes())
    features = metadata["feature_sets"]["all"]
    targets = metadata["targets"]
    changes = []
    evidence = []
    with duckdb.connect(config={"threads": 4, "memory_limit": "2GB"}) as db:
        for name in files[1:]:
            if before[0][name] != before[1][name]:
                diff = compare(db, args.baseline / name, args.candidate / name)
                changes.extend(diff)
                if name != "live.parquet":
                    evidence.extend(diagnostics(db, diff, features, targets))
    if hashes() != before:
        raise ValueError("Snapshot changed during comparison")
    print(
        json.dumps(
            dict(
                hashes=before,
                changes=changes,
                risk=candidates(features, changes),
                diagnostics=evidence,
            ),
            indent=2,
            allow_nan=False,
        )
    )
    if before[0] != before[1]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
