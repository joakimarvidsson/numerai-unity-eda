"""Date-weighted exploratory diagnostics for Numerai Classic v6.0 panels."""

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import statistics as stats
from collections.abc import Iterable, Iterator, Sequence
from datetime import date, timedelta
from html import escape
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast

import duckdb

from availability import eligibility, load_calendar
from leakage import audit_partition
from profiles import scan

Row = tuple[date, str, float | None, float | None, float | None, float | None, float | None]
MIN_ROWS = 20
MIN_DATES = 8


SPLITS = ("train", "validation")
V6_FIELDS = [
    "target_raw_return_20",
    "feature_intelligence_1",
    "feature_intelligence_41",
    "feature_adv_20d_factor",
    "feature_beta_factor",
]


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def projection(
    db: duckdb.DuckDBPyConnection, path: Path, fields: list[str], split: str | None = None
) -> Iterator[Row]:
    if len(fields) != 5 or len(set(fields)) != 5:
        raise ValueError("Select one target and four distinct features")
    for i, col in enumerate(fields):
        if i == 0 and col == "target":
            continue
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
    if split is not None:
        if split not in SPLITS:
            raise ValueError("Invalid split")
        if "data_type" in table.columns:
            table = table.filter(f"data_type = '{split}'")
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
        sorted(range(len(values)), key=lambda i: values[i]), key=lambda i: values[i]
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
    rows: Iterable[Row],
    split: str,
    boundary: date,
    as_of: date,
    horizon: int | None,
    embargo: int,
    calendar: dict[date, date] | None = None,
) -> dict[str, Any]:
    if (
        split not in ("train", "validation")
        or boundary >= as_of
        or (horizon is not None and horizon < 1)
        or embargo < 0
    ):
        raise ValueError("Invalid split or calendar windows")
    previous: dict[str, Row] = {}
    dates: list[date] = []
    history: list[dict[str, float | None]] = []
    counts = [0] * 5
    raw_values: list[float] = []
    observed = 0
    rng = random.Random(215)
    unknown = present = 0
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
            if not key or key != key.strip() or not key.isprintable() or key in current:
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
        labels = sum(r[2] is not None for r in current.values())
        present += labels
        training = split == "train"
        if horizon is None:
            status = eligibility(
                day, calendar or {}, boundary if training else as_of, embargo, training
            )
        else:
            end = day + timedelta(days=horizon + embargo)
            status = end < boundary if training else end <= as_of
        if status is None:
            unknown += n
        elif status:
            eligible += n
            mature += labels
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
                [r[i] for r in current.values()],
                [r[i + 1] for r in current.values()],
            )
            entry[f"{family}_stability"] = mean(
                rho(
                    [current[k][j] for k in common],
                    [previous[k][j] for k in common],
                )
                for j in (i, i + 1)
            )
        previous = current
        history.append(entry)
    if len(dates) < MIN_DATES:
        raise ValueError("Too few dates")

    def metric(key: str) -> dict[str, Any]:
        xs = [v for r in history if (v := r[key]) is not None]
        return {"mean": stats.fmean(xs) if xs else None, "dates": len(xs)}

    return dict(
        dates=len(dates),
        rows=total,
        eligible=eligible,
        unknown_timing=unknown,
        observed_labels=present,
        observed_eligible=mature,
        quartile_sample=len(raw_values),
        binned_share=[x / sum(counts) for x in counts],
        continuous_quartiles=[round(x, 6) for x in stats.quantiles(raw_values, method="inclusive")]
        if len(raw_values) >= 2
        else None,
        metrics={name: metric(name) for name in history[0]},
        missing_interval=interval([cast(float, r["missing"]) for r in history]),
    )


def difference(train: dict[str, Any], validation: dict[str, Any]) -> dict[str, Any]:
    a, b = [x["metrics"]["location"]["mean"] for x in (train, validation)]
    return dict(
        continuous_mean_change=None if a is None or b is None else b - a,
        binned_total_variation=(
            0.5
            * sum(
                abs(x - y)
                for x, y in zip(train["binned_share"], validation["binned_share"], strict=True)
            )
        ),
    )


def analyze(
    folder: Path,
    fields: list[str] | None = None,
    boundary: date | None = None,
    as_of: date | None = None,
    horizon: int | None = None,
    embargo: int = 0,
    calendar_path: Path | None = None,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Use Classic v6.0 metadata by default, or accept an explicit local projection."""
    classic = fields is None
    data: dict[str, Any] = {
        "source": "Numerai Classic v6.0" if classic else "Private local input",
        "horizon": horizon,
        "embargo": embargo,
    }
    if fields is None:
        fields = V6_FIELDS
        raw = (folder / "features.json").read_bytes()
        meta = json.loads(raw)
        sets = meta["feature_sets"]
        targets = meta["targets"]
        for label, names in [("targets", targets), *sets.items()]:
            pattern = (
                r"target(?:_[a-zA-Z0-9_]+)?" if label == "targets" else r"feature_[a-zA-Z0-9_]+"
            )
            if (
                not isinstance(names, list)
                or any(not isinstance(v, str) or not re.fullmatch(pattern, v) for v in names)
                or len(set(map(str.lower, names))) != len(names)
            ):
                raise ValueError("Malformed or overlapping feature and target identifiers")
        if any(not set(group) <= set(sets["all"]) for group in sets.values()):
            raise ValueError("Feature subset outside declared feature universe")
        if (
            fields[0] not in meta["targets"]
            or not set(fields[1:3]) <= set(sets["all"]) - set(sets["signals"])
            or not set(fields[3:]) <= set(sets["signals"])
        ):
            raise ValueError("Expected Classic v6.0 target and feature families")
        data["metadata_sha256"] = hashlib.sha256(raw).hexdigest()
        data["fields"] = fields
    else:
        sets = {"all": fields[1:], "signals": fields[3:]}
    data["fields_sha256"] = hashlib.sha256(json.dumps(fields).encode()).hexdigest()
    paths = {name: folder / f"{name}.parquet" for name in SPLITS}
    hashes = {name: sha(path) for name, path in paths.items()}
    live = folder / "live.parquet"
    if classic and live.is_file():
        data["live_sha256"] = sha(live)
    if classic and (pin := os.getenv("NUMERAI_V6_PIN")):
        reference = json.loads(Path(pin).expanduser().read_bytes())
        if (
            reference.get("metadata_sha256") != data["metadata_sha256"]
            or reference.get("live_sha256") != data.get("live_sha256")
            or any(reference.get(name, {}).get("sha256") != hashes[name] for name in paths)
        ):
            raise ValueError("Snapshot differs from pinned inputs")
    calendar = {}
    if calendar_path is not None:
        if horizon is not None:
            raise ValueError("Choose either a publication calendar or a horizon estimate")
        data["calendar_sha256"] = sha(calendar_path)
        calendar = load_calendar(calendar_path, fields[0], hashes)
        if sha(calendar_path) != data["calendar_sha256"]:
            raise ValueError("Calendar changed while reading")
    data["timing"] = (
        "estimate" if horizon is not None else ("calendar" if calendar_path else "unknown")
    )
    with duckdb.connect(
        config={"threads": 4, "memory_limit": "2GB", "allow_unsigned_extensions": False}
    ) as db:
        panels = {}
        if classic:
            signature = None
            for name, path in paths.items():
                table = db.read_parquet(str(path.resolve(strict=True)))
                if "data_type" not in table.columns:
                    raise ValueError("Classic v6.0 requires data_type")
                schema = dict(zip(table.columns, map(str, table.types), strict=True))
                if signature is not None and schema != signature:
                    raise ValueError("Inconsistent split schemas")
                signature = schema
                for prefix, expected in (("feature_", sets["all"]), ("target", targets)):
                    if {c for c in schema if c.lower().startswith(prefix)} != set(expected):
                        raise ValueError("Columns disagree with feature or target metadata")
                counts = dict(table.aggregate("data_type, count(*)").fetchall())
                allowed = {"validation", "test"} if name == "validation" else {"train"}
                if name not in counts or set(counts) - allowed:
                    raise ValueError(f"Unexpected data_type in {name} file")
                if name == "validation":
                    data["excluded_test_rows"] = counts.get("test", 0)
                    boundary, last = (
                        table.filter("data_type = 'validation'")
                        .aggregate("min(date::date), max(date::date)")
                        .fetchall()[0]
                    )
                    if counts.get("test"):
                        earliest, dated = (
                            table.filter("data_type = 'test'")
                            .aggregate("min(date::date), count(date)")
                            .fetchall()[0]
                        )
                        if dated != counts["test"] or earliest <= last:
                            raise ValueError("Test dates must follow validation")
                    if as_of is None:
                        as_of = last
        if boundary is None or as_of is None:
            raise ValueError("Missing split dates")
        data.update(boundary=str(boundary), as_of=str(as_of))
        for name, path in paths.items():
            table = db.read_parquet(str(path.resolve(strict=True)))
            panels[name] = (
                table.filter(f"data_type = '{name}'") if "data_type" in table.columns else table
            )
            rows = projection(db, path, fields, name)
            data[name] = summarize(rows, name, boundary, as_of, horizon, embargo, calendar)
        profiles = scan(db, panels, sets["all"], sets["signals"], batch_size)
        if not classic:
            profiles["features"] = {
                key: profiles["features"][f]
                for key, f in zip(
                    ("bin_1", "bin_2", "continuous_1", "continuous_2"), fields[1:], strict=True
                )
            }
        if classic and sha(folder / "features.json") != data["metadata_sha256"]:
            raise ValueError("Metadata changed while reading")
        if classic:
            partitions = dict(panels)
            if data["excluded_test_rows"]:
                partitions["test"] = db.read_parquet(str(paths["validation"])).filter(
                    "data_type='test'"
                )
            if "live_sha256" in data:
                partitions["live"] = db.read_parquet(str(live))
            coverage = {}
            previous = None
            for split, panel in partitions.items():
                report = audit_partition(db, panel, split, sets["all"], targets, batch_size)
                days = report["observable_targets_by_date"]
                if previous and min(days) <= previous:
                    raise ValueError("Audit dates overlap or run backwards")
                previous = max(days)
                coverage[split] = report
            data["copy_audit"] = coverage
            if "live_sha256" in data and sha(live) != data["live_sha256"]:
                raise ValueError("Live file changed during audit")
            if sha(folder / "features.json") != data["metadata_sha256"]:
                raise ValueError("Metadata changed during audit")
        data.update(profiles)
        for name, path in paths.items():
            if sha(path) != hashes[name]:
                raise ValueError("Dataset changed while reading")
            data[name]["sha256"] = hashes[name]
    data["drift"] = difference(data["train"], data["validation"])
    return data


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
            ("Observed in snapshot", "observed_labels"),
            ("Unknown publication timing", "unknown_timing"),
            ("Eligible and observed", "observed_eligible"),
            ("Eligible by timing rule", "eligible"),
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
        f"The pooled date-weighted continuous mean changed by {show(change['continuous_mean_change'])}. "
        "Changes can reflect different assets, missing observations or shifts in the values themselves."
    )
    notice = "Private local analysis. Do not redistribute this output."
    setup = f"Validation starts {data['boundary']}. Observation cutoff {data['as_of']}. Timing rule: {data['timing']}. Embargo: {data['embargo']} days."
    if data["horizon"] is not None:
        setup += f" Estimated horizon: {data['horizon']} calendar days."
    if data["timing"] == "unknown":
        setup += (
            " No publication calendar was provided. Zero eligible rows means timing is unverified."
        )
    if "excluded_test_rows" in data:
        setup += f" Excluded {data['excluded_test_rows']:,} test rows."
    if "copy_audit" in data:
        for partition, report in data["copy_audit"].items():
            checked = sum(bool(n) for n in report["observable_targets_by_date"].values())
            setup += f" {partition.capitalize()} dates with observable labels for copy checks: {checked}/{report['dates']}."
    note = "The pooled table uses two columns per family. Redundancy compares columns within each date. Stability compares matching assets across consecutive dates. Both use tie-aware ranks. Unknown timing is excluded from eligibility. Observed labels alone do not establish historical availability. No predictive associations are computed."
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
    features = data["features"]
    coverage = (
        f"{len(features):,} features. {data['common_tickers']:,} tickers appear in both periods. "
        "Changes are validation minus train. Shared means restrict both samples to those tickers. "
        "TV measures total variation in bin or country shares. Central dates have every row in bin 2."
    )
    flagged = [sum(bool(p[s].get("all_central_dates")) for p in features.values()) for s in SPLITS]
    coverage += (
        f" At least one such date occurred for {flagged[0]:,} training features and "
        f"{flagged[1]:,} validation features. This alone does not prove missingness."
    )
    columns = [
        "Feature",
        "Family",
        "Train missing",
        "Validation missing",
        "Mean change",
        "Shared mean change",
        "TV",
        "Central dates (train / validation)",
    ]
    feature_rows = []
    for name, profile in sorted(features.items(), key=lambda pair: pair[1]["family"] == "binned"):
        a, b = profile["train"], profile["validation"]
        drift = profile["change"]
        central = (
            f"{len(a['all_central_dates'])} / {len(b['all_central_dates'])}"
            if "all_central_dates" in a
            else "—"
        )
        feature_rows.append(
            [
                name,
                profile["family"],
                show(a["missing"], True),
                show(b["missing"], True),
                show(drift.get("mean")),
                show(drift.get("common_mean")),
                show(drift.get("total_variation")),
                central,
            ]
        )
    md.extend(
        ["## Feature profiles", coverage, "See features.csv and summary.json for the full results."]
    )
    feature_table = "<tr>" + "".join(f'<th scope="col">{h}</th>' for h in columns) + "</tr>"
    feature_body = "".join(
        f'<tr><th scope="row">{escape(row[0])}</th>'
        + "".join(f"<td>{escape(v)}</td>" for v in row[1:])
        + "</tr>"
        for row in feature_rows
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
div{{overflow:auto}}.profiles{{max-height:75vh}}.profiles thead{{position:sticky;top:0}}
.profiles table{{font-size:.88rem;font-variant-numeric:tabular-nums}}.profiles tbody tr:hover{{background:#e7f1ed}}
.profiles th[scope="row"]{{overflow-wrap:anywhere;min-width:14rem}}p{{max-width:72ch}}caption{{padding:1rem;font-weight:bold}}
</style><main><header>{escape(data["source"])} / {notice}</header><h1>{title}</h1>
<p>{setup}</p><p>{summary}</p><aside><h2>Missing continuous values</h2>{bars}</aside>
<div tabindex="0" role="region" aria-label="Split comparison"><table><caption>Inputs and date-level estimates</caption><thead><tr><th>Diagnostic</th><th>Train</th><th>Validation</th></tr></thead>
<tbody>{table}</tbody></table></div><p>{note}</p>
<h2>Feature profiles</h2><p>{coverage}</p>
<div class="profiles" tabindex="0" role="region" aria-label="Feature comparisons">
<table><thead>{feature_table}</thead><tbody>{feature_body}</tbody></table></div></main></html>"""
    out.mkdir(parents=True, exist_ok=True)
    with (out / "features.csv").open("w", newline="", encoding="utf-8") as stream:
        keys = [
            "observed",
            "missing",
            "mean",
            "common_observed",
            "common_missing",
            "common_mean",
            "quartiles",
            "distribution",
            "all_central_dates",
        ]
        changes = [
            "mean",
            "common_mean",
            "missing",
            "common_missing",
            "total_variation",
            "common_total_variation",
        ]
        writer = csv.writer(stream)
        writer.writerow(
            [
                "feature",
                "family",
                *(f"{s}_{k}" for s in SPLITS for k in keys),
                *(f"change_{k}" for k in changes),
            ]
        )
        for name, record in features.items():
            values = [record[s].get(k) for s in SPLITS for k in keys]
            writer.writerow(
                [
                    name,
                    record["family"],
                    *(json.dumps(v) if isinstance(v, (list, dict)) else v for v in values),
                    *(record["change"].get(k) for k in changes),
                ]
            )
    for filename, body in [
        ("report.md", "\n\n".join(md)),
        ("summary.json", json.dumps(data, indent=2, allow_nan=False)),
        ("report.html", html),
    ]:
        (out / filename).write_text(body + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    classic = modes.add_parser("classic", help="Analyze Numerai Classic v6.0")
    classic.add_argument("--data", type=Path, default=os.getenv("NUMERAI_V6_DATA"))
    classic.add_argument("--as-of", type=date.fromisoformat)
    classic.add_argument("--batch-size", type=int, default=32)
    local = modes.add_parser("local")
    local.add_argument("--data", type=Path, required=True)
    local.add_argument("--binned", nargs=2, required=True)
    local.add_argument("--continuous", nargs=2, required=True)
    local.add_argument("--target", required=True)
    local.add_argument("--boundary", type=date.fromisoformat, required=True)
    local.add_argument("--as-of", type=date.fromisoformat, required=True)
    for mode in (classic, local):
        timing = mode.add_mutually_exclusive_group()
        timing.add_argument("--calendar", type=Path, default=None)
        timing.add_argument("--horizon-days", type=int)
        mode.add_argument("--embargo-days", type=int, default=0)
    args = parser.parse_args()
    if args.data is None:
        parser.error("Provide --data or set NUMERAI_V6_DATA to your Classic v6.0 directory")
    custom = args.command == "local"
    data = analyze(
        args.data.expanduser(),
        [args.target, *args.binned, *args.continuous] if custom else None,
        args.boundary if custom else None,
        args.as_of,
        args.horizon_days,
        args.embargo_days,
        args.calendar,
        getattr(args, "batch_size", 32),
    )
    out = Path(".private") / hashlib.sha256(json.dumps(data).encode()).hexdigest()[:16]
    if out.parent.is_symlink() or out.is_symlink():
        raise FileExistsError("Refusing symlinked output")
    out.parent.mkdir(mode=0o700, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as scratch:
        stage = Path(scratch) / "report"
        render(data, stage)
        if out.exists():
            for file in stage.iterdir():
                existing = out / file.name
                if (
                    existing.is_symlink()
                    or not existing.is_file()
                    or file.read_bytes() != existing.read_bytes()
                ):
                    raise FileExistsError("Existing report differs or is incomplete")
        else:
            stage.rename(out)
    print(out)


if __name__ == "__main__":
    main()
