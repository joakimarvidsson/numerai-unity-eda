"""Evaluate saved predictions after freezing all model settings."""

import argparse
import csv
import json
from pathlib import Path

import duckdb
import numpy as np
import pyarrow.parquet as pq

from experiment import FOLDS, GAPS, SEEDS
from experiment_metrics import _gaussian_grid, circular_interval, paired, summary
from unity import sha


def aligned(tickers, keys):
    if len(keys) != len(tickers) or len(set(keys)) != len(keys):
        raise ValueError("Key mismatch")
    order = np.argsort(keys)
    reverse = np.argsort(np.argsort(tickers))
    take = order[reverse]
    if not np.array_equal(keys[take], tickers):
        raise ValueError("Ticker mismatch")
    return take


def pearson(matrix, y):
    a = matrix - matrix.mean(axis=0)
    b = y - y.mean()
    return (a.T @ b) / (np.linalg.norm(a, axis=0) * np.linalg.norm(b))


def score(pred, y, neutral):
    if not all(np.isfinite(v).all() for v in (pred, y, neutral)):
        raise ValueError("Invalid observations")
    grid = _gaussian_grid(len(y))
    z = np.empty(pred.shape)
    for i, p in enumerate(pred.T):
        _, inv, n = np.unique(p, return_inverse=True, return_counts=True)
        z[:, i] = grid[(2 * n.cumsum() - n - 1)[inv]]

    def power(x):
        return np.sign(x) * np.abs(x) ** 1.5

    raw = pearson(power(z), power(y - y.mean()))
    design = np.column_stack((neutral, np.ones(len(y))))
    residual = z - design @ np.linalg.lstsq(design, z, rcond=1e-6)[0]
    ncorr = pearson(residual, y)
    if not np.isfinite([raw, ncorr]).all():
        raise ValueError("Degenerate scores")
    return raw, ncorr


def benchmark_days(path):
    t = pq.read_table(path)
    days = t.column("date").to_numpy()
    starts = np.r_[0, np.flatnonzero(days[1:] != days[:-1]) + 1, len(days)]
    if (days[starts[:-1]][1:] <= days[starts[:-1]][:-1]).any():
        raise ValueError("Unsorted benchmark")
    return {str(days[i]): t.slice(i, j - i) for i, j in zip(starts[:-1], starts[1:], strict=True)}


def check_dates(root, dates, holdout):
    expected = []
    for split in ("train", "validation"):
        table = duckdb.read_parquet(str(root / f"{split}.parquet"))
        days = (
            table.filter(f"data_type='{split}'")
            .project("date::date as day")
            .distinct()
            .order("day")
            .fetchall()
        )
        expected.extend(str(d) for (d,) in days if d.year >= 2013 and (d.year >= 2025) == holdout)
    if not expected or expected != dates:
        raise ValueError("Missing or unexpected prediction dates")


def evaluate(root, folder, holdout):
    config = json.loads((folder / "run.json").read_text())
    gaps, seeds = ((20,), (0,)) if config.get("protocol") == "nested" else (GAPS, SEEDS)
    for name, digest in config["hashes"][0].items():
        if sha(root / name) != digest:
            raise ValueError("Snapshot mismatch")
    dates = sorted(f.stem for f in folder.glob("*.npz") if (f.stem >= "2025-01-01") == holdout)
    check_dates(root, dates, holdout)
    rows = []
    for split in ("train", "validation"):
        if holdout and split == "train":
            continue
        bench = benchmark_days(root / f"{split}_benchmark_models.parquet")
        f = pq.ParquetFile(root / f"{split}_neutralizer.parquet")
        for j in range(f.num_row_groups):
            d = f.read_row_group(j, columns=["date"]).column(0).to_numpy()
            day = str(d[0])
            if day not in dates:
                continue
            if not (d == day).all():
                raise ValueError("Expected single-era neutralizer groups")
            block = f.read_row_group(j)
            if set(block.column("data_type").to_pylist()) != {split}:
                raise ValueError("Invalid neutralizer split")
            with np.load(folder / (day + ".npz")) as data:
                keys = data["tickers"]
                perm = aligned(keys, block.column("numerai_ticker").to_numpy())
                neutral = np.column_stack(
                    [
                        block.column(k).to_numpy()
                        for k in block.column_names
                        if k.startswith("neutralizer_column_")
                    ]
                )[perm]
                bm = bench[day]
                bp = bm.column("lgbm_jupiter_60").to_numpy()[
                    aligned(keys, bm.column("numerai_ticker").to_numpy())
                ]
                pred = data["pred"]
                if pred.shape != (len(keys), len(gaps) * len(seeds) * 5):
                    raise ValueError("Unexpected model count")
                raw, nc = score(np.column_stack([pred, bp]), data["y"], neutral)
                similarity = pearson(pred.astype(float), bp.astype(float))
                fold = next(a for a, b in FOLDS if a <= int(day[:4]) <= b)
                i = 0
                for gap in gaps:
                    for seed in seeds:
                        for group in "ABCDE":
                            rows.append(
                                dict(
                                    day=day,
                                    fold=fold,
                                    gap=gap,
                                    seed=seed,
                                    group=group,
                                    corr=raw[i],
                                    ncorr=nc[i],
                                    exposure=data["peaks"][i],
                                    benchmark_corr=raw[-1],
                                    benchmark_ncorr=nc[-1],
                                    similarity=similarity[i],
                                )
                            )
                            i += 1
            if j % 50 == 0:
                print(day, flush=True)
    if [r["day"] for r in rows[:: len(gaps) * len(seeds) * 5]] != dates:
        raise ValueError("Incomplete date alignment")
    return rows


def aggregate(rows):
    from collections import defaultdict

    series = defaultdict(list)
    for row in rows:
        for fold in [row["fold"], "pooled"] if row["fold"] != 2025 else [2025]:
            series[fold, row["gap"], row["seed"], row["group"]].append(row)
    result = []
    for (fold, gap, seed, group), values in series.items():
        for metric in ("corr", "ncorr"):
            scores = [r[metric] for r in values]
            for ref in ["A", "B"] if group == "C" else ["A"]:
                control = series[fold, gap, seed, ref]
                if [r["day"] for r in values] != [r["day"] for r in control]:
                    raise ValueError("Unpaired dates")
                lo, hi = (
                    circular_interval(np.array(scores) - [r[metric] for r in control])
                    if len(scores) > 20
                    else (None, None)
                )
                result.append(
                    dict(
                        fold=fold,
                        gap=gap,
                        seed=seed,
                        group=group,
                        metric=metric,
                        reference=ref,
                        circular_low=lo,
                        circular_high=hi,
                        dates=len(values),
                        **summary(scores),
                        **paired(scores, [r[metric] for r in control]),
                        exposure=np.mean([r["exposure"] for r in values]),
                        benchmark=np.mean([r["benchmark_" + metric] for r in values]),
                        similarity=np.mean([r["similarity"] for r in values]),
                    )
                )
    return result


def save(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--holdout", action="store_true")
    args = parser.parse_args()
    prefix = "holdout" if args.holdout else "walk"
    results = evaluate(args.root, args.folder, args.holdout)
    save(args.folder / f"{prefix}-weekly.csv", results)
    save(args.folder / f"{prefix}-summary.csv", aggregate(results))
