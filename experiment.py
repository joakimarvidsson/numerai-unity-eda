"""Private, expanding-window ridge ablations on two hash-pinned Unity downloads."""

import argparse
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from revision_risk import candidates
from unity import sha

FOLDS = ((2013, 2015), (2016, 2018), (2019, 2020), (2021, 2022), (2023, 2024), (2025, 2026))
GAPS = (20, 16, 24)
SEEDS = (0, 17, 43, 97)
TARGET = "target_jupiter_60"


def design(shared, changed):
    agility = [k for k in changed if k.startswith("feature_agility_")]
    constitution = [k for k in changed if k.startswith("feature_constitution_")]
    if (
        len(agility) != 3
        or len(constitution) != 12
        or len(changed) != 15
        or set(shared) & set(changed)
    ):
        raise ValueError("Expected the reviewed three and twelve feature families")
    original = ["old_" + k for k in changed]
    return dict(
        A=shared,
        B=shared + original,
        C=shared + changed,
        D=shared + agility,
        E=shared + constitution,
    )


def inputs(roots, report):
    for root, expected in zip(roots, report["hashes"], strict=True):
        for name in ("features.json", "train.parquet", "validation.parquet"):
            if sha(root / name) != expected[name]:
                raise ValueError("Snapshot mismatch or reversed inputs")
    all_features = json.loads((roots[0] / "features.json").read_bytes())["feature_sets"]["all"]
    changed = sorted({row["column"] for row in report["changes"]})
    shared = candidates(all_features, report["changes"])["unchanged_candidates"]
    if shared != report["risk"]["unchanged_candidates"] or not set(changed) <= set(all_features):
        raise ValueError("Inconsistent comparison")
    return shared, changed


def panels(roots, shared, changed):
    keys = ["date", "numerai_ticker", "data_type", TARGET]
    prev = None
    for split in ("train", "validation"):
        streams = [
            pq.ParquetFile(p / (split + ".parquet")).iter_batches(
                batch_size=32768, columns=keys + cols
            )
            for p, cols in zip(roots, [shared + changed, changed], strict=True)
        ]
        pending = []
        for a, b in zip(*streams, strict=True):
            if any(not a.column(k).equals(b.column(k)) for k in keys):
                raise ValueError("Unaligned keys or labels")
            dt = a.column("date").to_numpy(zero_copy_only=False)
            breaks = np.r_[0, np.flatnonzero(dt[1:] != dt[:-1]) + 1, len(dt)]
            for i, j in zip(breaks[:-1], breaks[1:], strict=True):
                day = date.fromisoformat(dt[i])
                if prev is not None and day != prev:
                    if day < prev:
                        raise ValueError("Out of order panel")
                    if pending:
                        yield prev, pending
                    pending = []
                prev = day
                kind = a.column("data_type").slice(i, j - i).to_pylist()
                if split == "validation" and set(kind) == {"test"}:
                    continue
                if set(kind) != {split}:
                    raise ValueError("Unexpected partition")
                pending.append((a.slice(i, j - i), b.slice(i, j - i)))
        if pending:
            yield prev, pending
        pending = []


def matrix(parts, shared, changed, countries):
    def values(side, k):
        return np.concatenate([p[side].column(k).to_numpy(zero_copy_only=False) for p in parts])

    tickers = values(0, "numerai_ticker").astype(str)
    if len(set(tickers)) != len(tickers):
        raise ValueError("Duplicate ticker")
    y = values(0, TARGET).astype(float)
    if not np.isfinite(y).all():
        raise ValueError("Missing target")
    country = values(0, "feature_country")
    numeric = [k for k in shared if k != "feature_country"]
    cols = [values(0, k) for k in numeric + changed] + [values(1, k) for k in changed]
    x = np.column_stack(cols + [country == k for k in countries]).astype(np.float32)
    if np.isinf(x).any():
        raise ValueError("Infinite input")
    # Only the current cross-section enters this transform, including at prediction time.
    x -= np.nansum(x, axis=0, dtype=float) / np.maximum(1, np.isfinite(x).sum(axis=0))
    np.nan_to_num(x, copy=False)
    x /= np.maximum(np.sqrt(np.einsum("ij,ij->j", x, x) / len(y)), 1e-7)
    return tickers, x, y - y.mean()


def cutoff(year, gap):
    return date(year, 1, 1) - timedelta(weeks=gap)


def fit(gram, rhs, weight, groups):
    predictions = []
    for g in groups.values():
        sub = gram[np.ix_(g, g)] / weight
        sub.flat[:: len(g) + 1] += 1.0
        coef = np.zeros(len(rhs))
        coef[g] = np.linalg.solve(sub, rhs[g] / weight)
        predictions.append(coef)
    return np.column_stack(predictions)


def run(roots, report, out):
    shared, changed = inputs(roots, report)
    if len(shared) != 1025:
        raise ValueError("Unexpected feature count")
    groups = design(shared, changed)
    # Learn the country vocabulary from the initial training period only.
    countries = sorted(
        set(
            pq.read_table(
                roots[0] / "train.parquet",
                columns=["feature_country"],
                filters=[("date", "<", "2012-01-01")],
            )
            .column(0)
            .to_pylist()
        )
    )
    names = [k for k in shared if k != "feature_country"] + ["old_" + k for k in changed] + changed
    idx = {
        g: [names.index(k) for k in fields if k != "feature_country"]
        + list(range(len(names), len(names) + len(countries)))
        for g, fields in groups.items()
    }
    width = len(names) + len(countries)
    gram = np.zeros((len(SEEDS), width, width))
    rhs = np.zeros((len(SEEDS), width))
    weights = np.zeros(len(SEEDS))
    rng = [np.random.default_rng(seed) for seed in SEEDS[1:]]
    snapshots = {}
    log = []
    last = None
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for i, (day, parts) in enumerate(panels(roots, shared, changed)):
        for start, _ in FOLDS:
            for gap in GAPS:
                if day >= cutoff(start, gap) and (start, gap) not in snapshots:
                    if last is None or last >= cutoff(start, gap):
                        raise ValueError("Invalid embargo")
                    snapshots[start, gap] = np.column_stack(
                        [fit(a, b, w, idx) for a, b, w in zip(gram, rhs, weights, strict=True)]
                    )
                    log.append(dict(start=start, gap=gap, last_train=str(last), train_dates=i))
                    print(log[-1], flush=True)
        tickers, x, y = matrix(parts, shared, changed, countries)
        for start, end in FOLDS:
            if start <= day.year <= end:
                coef = np.column_stack([snapshots[start, g] for g in GAPS])
                pred = x @ coef.astype("f")
                # Maximum absolute raw Pearson exposure within the group's own inputs.
                centered = pred - pred.mean(axis=0)
                exposure = np.abs(x.T @ centered) / (
                    np.sqrt(len(y)) * np.linalg.norm(centered, axis=0)
                )
                peaks = np.array(
                    [
                        exposure[g, j].max()
                        for j, g in enumerate(list(idx.values()) * (len(GAPS) * len(SEEDS)))
                    ]
                )
                np.savez(out / f"{day}.npz", tickers=tickers, pred=pred, y=y, peaks=peaks)
        if day < cutoff(2025, min(GAPS)):
            if i % 20 == 0:
                block = np.array([1.0] + [r.exponential() for r in rng])
            gram += block[:, None, None] * ((x.T @ x) / len(y))
            rhs += block[:, None] * (x.T @ y / len(y))
            weights += block
            last = day
        if i % 100 == 0:
            print(i, day, flush=True)
    inputs(roots, report)
    (out / "run.json").write_text(
        json.dumps(
            dict(fits=log, hashes=report["hashes"], countries=countries, dates=i + 1), indent=2
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("baseline", "candidate", "report", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    run([args.baseline, args.candidate], json.loads(args.report.read_text()), args.out)
