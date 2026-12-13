"""Date-weighted exploratory diagnostics for local Unity-like panels."""

import argparse
import hashlib
import json
import math
import random
import re
import statistics as stats
from collections.abc import Iterable, Iterator, Sequence
from datetime import date, timedelta
from html import escape
from itertools import groupby
from pathlib import Path
from typing import Any, cast

import duckdb

Row = tuple[date, str, float | None, float | None, float | None, float | None, float | None]
MIN_ROWS = 20
MIN_DATES = 8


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


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def projection(db: duckdb.DuckDBPyConnection, path: Path, fields: list[str]) -> Iterator[Row]:
    if len(fields) != 5 or len(set(fields)) != 5:
        raise ValueError("Select one target and four distinct features")
    for i, col in enumerate(fields):
        if not re.fullmatch(("feature_" if i else "target_") + r"[a-zA-Z0-9_]+", col):
            raise ValueError("Expected target_ and feature_ column names")
    absolute = path.resolve(strict=True)
    if any(c in str(absolute) for c in "*?[]") or not absolute.is_file():
        raise ValueError("Expected one local parquet file")
    table = db.read_parquet(str(absolute))
    required = ["date", "numerai_ticker", *fields]
    if not set(required).issubset(table.columns):
        raise ValueError("Required column missing")
    types = dict(zip(table.columns, map(str, table.types), strict=True))
    for col in fields:
        if not re.fullmatch("U?(TINYINT|SMALLINT|INTEGER|BIGINT)|DOUBLE|FLOAT", types[col]):
            raise ValueError("Expected numeric target and features")
    table.create_view("source_panel", replace=True)
    sql = ", ".join(f'CAST("{c}" AS DOUBLE)' for c in fields)
    cursor = db.execute(
        f'SELECT CAST("date" AS DATE), CAST(numerai_ticker AS VARCHAR), {sql} FROM source_panel ORDER BY 1,2'
    )
    while batch := cursor.fetchmany(4096):
        yield from batch


def ranks(values: list[float]) -> list[float]:
    out = [0.0] * len(values)
    start = 0
    for _, ids in groupby(
        sorted(range(len(values)), key=values.__getitem__), key=values.__getitem__
    ):
        group = list(ids)
        # The ordinal positions of ties are consecutive in sorted order.
        for k in group:
            out[k] = start + (len(group) + 1) / 2
        start += len(group)
    return out


def rho(x: Sequence[float | None], y: Sequence[float | None]) -> float | None:
    pairs = [(a, b) for a, b in zip(x, y, strict=True) if a is not None and b is not None]
    if len(pairs) < MIN_ROWS:
        return None
    left, right = zip(*pairs, strict=True)
    if len(set(left)) < 2 or len(set(right)) < 2:
        return None
    return stats.correlation(ranks(list(left)), ranks(list(right)))


def mean(values: Iterable[float | None]) -> float | None:
    items = [v for v in values if v is not None]
    return stats.fmean(items) if items else None


def interval(series: list[float]) -> list[float] | None:
    if len(series) < 16:
        return None
    rng = random.Random(217)
    means = []
    for _ in range(1000):
        draw: list[float] = []
        while len(draw) < len(series):
            j = rng.randrange(len(series) - 3)
            draw.extend(series[j : j + 4])
        means.append(stats.fmean(draw[: len(series)]))
    means.sort()
    return [round(means[k], 6) for k in (24, 974)]


def summarize(
    rows: Iterable[Row], split: str, boundary: date, as_of: date, horizon: int, embargo: int
) -> dict[str, Any]:
    if split not in ("train", "validation") or boundary >= as_of or horizon < 1 or embargo < 0:
        raise ValueError("Invalid split or calendar windows")
    previous: dict[str, Row] = {}
    dates: list[date] = []
    history: list[dict[str, float | None]] = []
    counts = [0] * 5
    raw_values: list[float] = []
    observed = 0
    rng = random.Random(215)
    total = mature = eligible = 0
    for day, batch in groupby(rows, key=lambda r: r[0]):
        if not isinstance(day, date) or (dates and day <= dates[-1]):
            raise ValueError("Expected strictly ordered groups of dates")
        if (day < boundary) != (split == "train") or day > as_of:
            raise ValueError("Date outside declared split")
        dates.append(day)
        current: dict[str, Row] = {}
        for row in batch:
            key = row[1]
            if not key or key in current:
                raise ValueError("Missing or duplicate ticker within a date")
            if any(v is not None and not math.isfinite(v) for v in row[2:]):
                raise ValueError("Nonfinite numeric input")
            for b in row[3:5]:
                if b is None or b not in range(5):
                    raise ValueError("Invalid binned feature")
                counts[int(b)] += 1
            current[key] = row
        n = len(current)
        if n < MIN_ROWS:
            raise ValueError("Too few rows for a date")
        total += n
        end = day + timedelta(days=horizon + embargo)
        if end < boundary if split == "train" else end <= as_of:
            eligible += n
            mature += sum(r[2] is not None for r in current.values())
        raw = [v for r in current.values() for v in r[5:] if v is not None]
        for value in raw:
            observed += 1
            if observed <= 100_000:
                raw_values.append(value)
            elif (idx := rng.randrange(observed)) < 100_000:
                raw_values[idx] = value
        common = sorted(current.keys() & previous.keys())
        entry: dict[str, float | None] = dict(
            assets=n,
            turnover=1 - len(common) / len(current.keys() | previous.keys()) if previous else None,
            missing=1 - len(raw) / (2 * n),
            location=mean(raw),
            central=sum(v == 2 for r in current.values() for v in r[3:5]) / (2 * n),
        )
        for family, i in (("binned", 3), ("continuous", 5)):
            entry[f"{family}_redundancy"] = rho(
                [cast(float | None, r[i]) for r in current.values()],
                [cast(float | None, r[i + 1]) for r in current.values()],
            )
            entry[f"{family}_stability"] = mean(
                rho(
                    [cast(float | None, current[k][j]) for k in common],
                    [cast(float | None, previous[k][j]) for k in common],
                )
                for j in (i, i + 1)
            )
        previous = current
        history.append(entry)
    if len(dates) < MIN_DATES:
        raise ValueError("Too few dates")

    def metric(key: str) -> dict[str, Any]:
        xs = [v for r in history if (v := r[key]) is not None]
        return {"mean": round(stats.fmean(xs), 6) if xs else None, "dates": len(xs)}

    return dict(
        dates=len(dates),
        rows=total,
        eligible=eligible,
        observed_eligible=mature,
        quartile_sample=len(raw_values),
        binned_share=[round(x / sum(counts), 6) for x in counts],
        continuous_quartiles=[round(x, 6) for x in stats.quantiles(raw_values, method="inclusive")]
        if len(raw_values) >= 2
        else None,
        metrics={name: metric(name) for name in history[0]},
        missing_interval=interval([cast(float, r["missing"]) for r in history]),
    )


def difference(train: dict[str, Any], validation: dict[str, Any]) -> dict[str, Any]:
    a, b = [x["metrics"]["location"]["mean"] for x in (train, validation)]
    return dict(
        continuous_mean_change=None if a is None or b is None else round(b - a, 6),
        binned_total_variation=round(
            0.5
            * sum(
                abs(x - y)
                for x, y in zip(train["binned_share"], validation["binned_share"], strict=True)
            ),
            6,
        ),
    )


def demo() -> dict[str, Any]:
    boundary = date(2022, 1, 7) + timedelta(weeks=40)
    end = date(2022, 1, 7) + timedelta(weeks=71)
    rows = list(synthetic())
    result: dict[str, Any] = {
        "source": "Synthetic control",
        "horizon": 28,
        "embargo": 7,
        "boundary": str(boundary),
        "as_of": str(end),
    }
    for split in ("train", "validation"):
        result[split] = summarize(
            (r for r in rows if (r[0] < boundary) == (split == "train")),
            split,
            boundary,
            end,
            28,
            7,
        )
    result["drift"] = difference(result["train"], result["validation"])
    return result


def render(data: dict[str, Any], out: Path) -> None:
    headings = ("Diagnostic", "Train", "Validation")
    train, valid = data["train"], data["validation"]

    def show(value: float | None, pc: bool = False) -> str:
        if value is None:
            return "Unavailable"
        return f"{value:.2%}" if pc else f"{value:.3f}"

    def cell(s: dict[str, Any], name: str) -> str:
        m = s["metrics"][name]
        return (
            show(m["mean"], name in {"missing", "central", "turnover"}) + f" ({m['dates']} dates)"
        )

    rows = [
        (label, str(train[key]), str(valid[key]))
        for label, key in [
            ("Dates", "dates"),
            ("Rows", "rows"),
            ("Quartile sample", "quartile_sample"),
            ("Mature and observed", "observed_eligible"),
            ("Mature by calendar rule", "eligible"),
        ]
    ]
    for key in train["metrics"]:
        rows.append((key.replace("_", " ").capitalize(), cell(train, key), cell(valid, key)))
    for key, label in [
        ("missing_interval", "Missingness · 95% block interval"),
        ("continuous_quartiles", "Continuous · p25 / p50 / p75"),
        ("binned_share", "Share in bins 0 to 4"),
    ]:
        vals = [
            " / ".join(show(x, key != "continuous_quartiles") for x in s[key])
            if s[key]
            else "Unavailable"
            for s in (train, valid)
        ]
        rows.append((label, vals[0], vals[1]))
    title = "Unity panel diagnostics"
    change = data["drift"]
    summary = (
        f"Binned total variation was {show(change['binned_total_variation'])}. "
        f"The date-weighted continuous mean changed by {show(change['continuous_mean_change'])}. "
        "Changes can reflect different assets, missing observations or shifts in the values themselves."
    )
    notice = (
        "Generated example only. No Numerai observations or performance estimates."
        if data["source"] == "Synthetic control"
        else "Private local analysis. Do not redistribute this output."
    )
    setup = f"Validation starts {data['boundary']}. Observation cutoff {data['as_of']}. Calendar horizon {data['horizon']} days plus {data['embargo']} days of embargo."
    note = "Two columns per family. Redundancy compares columns within each date. Stability compares matching assets across consecutive dates. Both use tie-aware ranks. Label eligibility is a user-defined calendar approximation. No predictive associations are computed."
    md = [
        f"# {title}",
        f"**{data['source']}** · {notice}",
        setup,
        summary,
        "\n".join(
            ["| " + " | ".join(headings) + " |", "| --- | ---: | ---: |"]
            + ["| " + " | ".join(row) + " |" for row in rows]
        ),
        note,
    ]
    table = "".join(
        f'<tr><th scope="row">{escape(k)}</th><td>{escape(a)}</td><td>{escape(b)}</td></tr>'
        for k, a, b in rows
    )
    bars = ""
    for name, s in [("Train", train), ("Validation", valid)]:
        value = s["metrics"]["missing"]["mean"]
        bars += f'<label>{name} · {show(value, True)}<meter min="0" max="1" value="{value}"></meter></label>'
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{title}</title>
<style>
body{{max-width:960px;margin:3rem auto;padding:0 5%;font:17px/1.55 system-ui;color:#132f39;background:#f8faf7}}
header{{color:#00635b;font-weight:bold}} h1{{font-size:clamp(2rem,5vw,4rem);letter-spacing:-.045em;line-height:1.1}}
aside{{padding:1rem 1.4rem;background:#153e45;color:white;border-radius:1rem}}
meter{{width:100%;height:1.3rem}} table{{width:100%;border-collapse:collapse;font-size:1rem}} th,td{{padding:.8rem;border-bottom:1px solid #bacac6;text-align:left}}thead{{background:#dcebe5}}
div{{overflow:auto}}p{{max-width:72ch}}caption{{padding:1rem;font-weight:bold}}
</style><main><header>{escape(data["source"])} / {notice}</header><h1>{title}</h1>
<p>{setup}</p><p>{summary}</p><aside><h2>Missing continuous values</h2>{bars}</aside>
<div tabindex="0" role="region" aria-label="Split comparison"><table><caption>Inputs and date-level estimates</caption><thead><tr><th>Diagnostic</th><th>Train</th><th>Validation</th></tr></thead>
<tbody>{table}</tbody></table></div><p>{note}</p></main></html>"""
    out.mkdir(parents=True, exist_ok=True)
    for filename, body in [
        ("report.md", "\n\n".join(md)),
        ("summary.json", json.dumps(data, indent=2, allow_nan=False)),
        ("report.html", html),
    ]:
        (out / filename).write_text(body + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    sample = modes.add_parser("demo")
    sample.add_argument("--out", type=Path, default=Path("demo"))
    local = modes.add_parser("local")
    local.add_argument("--data", type=Path, required=True)
    local.add_argument("--binned", nargs=2, required=True)
    local.add_argument("--continuous", nargs=2, required=True)
    local.add_argument("--target", required=True)
    local.add_argument("--boundary", type=date.fromisoformat, required=True)
    local.add_argument("--as-of", type=date.fromisoformat, required=True)
    local.add_argument("--horizon-days", type=int, required=True)
    local.add_argument("--embargo-days", type=int, required=True)
    args = parser.parse_args()
    if args.command == "demo":
        render(demo(), args.out)
        return
    fields = [args.target, *args.binned, *args.continuous]
    data: dict[str, Any] = {
        "source": "Private local input",
        "boundary": str(args.boundary),
        "as_of": str(args.as_of),
        "horizon": args.horizon_days,
        "embargo": args.embargo_days,
        "fields_sha256": hashlib.sha256(json.dumps(fields).encode()).hexdigest(),
    }
    with duckdb.connect(
        config={"threads": 1, "memory_limit": "1GB", "allow_unsigned_extensions": False}
    ) as db:
        for split in ("train", "validation"):
            path = args.data / (split + ".parquet")
            checksum = sha(path)
            rows = projection(db, path, fields)
            data[split] = summarize(
                rows, split, args.boundary, args.as_of, args.horizon_days, args.embargo_days
            )
            if sha(path) != checksum:
                raise ValueError("Dataset changed while reading")
            data[split]["sha256"] = checksum
    data["drift"] = difference(data["train"], data["validation"])
    out = Path(".private") / hashlib.sha256(json.dumps(data).encode()).hexdigest()[:16]
    if Path(".private").is_symlink() or out.is_symlink() or out.exists():
        raise FileExistsError("Choose a fresh working directory for this snapshot")
    render(data, out)
    print(out)


if __name__ == "__main__":
    main()
