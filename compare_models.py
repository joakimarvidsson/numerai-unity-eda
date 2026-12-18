"""Compare frozen LightGBM runs with the two ridge controls and supplied benchmark."""

import argparse
import csv
from pathlib import Path

import numpy as np

from experiment import FOLDS, GAPS, SEEDS
from experiment_metrics import circular_interval, paired, summary
from score_experiment import save


def read(path):
    values = {}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            key = (row["day"], int(row["gap"]), int(row["seed"]), row["group"])
            if key in values:
                raise ValueError("Duplicate weekly score")
            values[key] = {
                k: float(row[k]) for k in ("corr", "ncorr", "benchmark_corr", "benchmark_ncorr")
            }
    return values


def comparisons(trees, matched, ridge, holdout):
    if not trees or not trees.keys() == matched.keys() == ridge.keys():
        raise ValueError("Unaligned score rows")
    for k, v in trees.items():
        for name in ("benchmark_corr", "benchmark_ncorr"):
            if any(abs(v[name] - r[k][name]) > 1e-8 for r in (matched, ridge)):
                raise ValueError("Inconsistent benchmark")
    windows = [(str(a), a, b) for a, b in FOLDS if (a == 2025) == holdout]
    if not holdout:
        windows.append(("pooled", 2013, 2024))
    all_days = sorted({k[0] for k in trees})
    result = []
    for fold, start, end in windows:
        days = [d for d in all_days if start <= int(d[:4]) <= end]
        if len(days) <= 20:
            raise ValueError("Too few evaluation dates")
        for metric in ("corr", "ncorr"):
            for gap in GAPS:
                for seed in SEEDS:
                    for group in "ABCDE":
                        keys = [(d, gap, seed, group) for d in days]
                        scores = np.array([trees[k][metric] for k in keys])
                        refs = {
                            "full_ridge": [ridge[k][metric] for k in keys],
                            "matched_ridge": [matched[k][metric] for k in keys],
                            "benchmark": [trees[k]["benchmark_" + metric] for k in keys],
                        }
                        for name, reference in refs.items():
                            diff = paired(scores, reference)
                            low, high = circular_interval(scores - reference)
                            result.append(
                                dict(
                                    fold=fold,
                                    metric=metric,
                                    gap=gap,
                                    seed=seed,
                                    group=group,
                                    reference=name,
                                    dates=len(keys),
                                    tree_mean=float(scores.mean()),
                                    reference_mean=float(np.mean(reference)),
                                    reference_sharpe=summary(reference)["sharpe"],
                                    **diff,
                                    circular_low=low,
                                    circular_high=high,
                                )
                            )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("ridge", type=Path)
    args = parser.parse_args()
    for period in ("walk", "holdout"):
        paths = [args.runs / "lightgbm", args.runs / "sample_ridge", args.ridge]
        data = [read(p / f"{period}-weekly.csv") for p in paths]
        save(args.runs / f"{period}-contrasts.csv", comparisons(*data, holdout=period == "holdout"))
