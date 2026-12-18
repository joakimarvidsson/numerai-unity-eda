"""Paired LightGBM experiments with the ridge protocol."""

import argparse
import json
from datetime import date
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pyarrow.parquet as pq

from experiment import FOLDS, GAPS, SEEDS, cutoff, design, inputs, matrix, panels


def prepare(roots, report, out, vocabulary_end="2012-01-01"):
    shared, changed = inputs(roots, report)
    groups = design(shared, changed)
    countries = sorted(
        set(
            pq.read_table(
                roots[0] / "train.parquet",
                columns=["feature_country"],
                filters=[("date", "<", vocabulary_end)],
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
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    days = []
    rng = [np.random.default_rng(seed) for seed in SEEDS[1:]]
    offset = 0
    with (out / "features.bin").open("wb") as stream:
        for i, (day, parts) in enumerate(panels(roots, shared, changed)):
            if i % 20 == 0:
                block = [1.0] + [r.exponential() for r in rng]
            tickers, x, y = matrix(parts, shared, changed, countries)
            x.tofile(stream)
            np.savez(out / f"{day}.npz", tickers=tickers, y=y)
            days.append(dict(day=str(day), offset=offset, n=len(y), block=block))
            offset += len(y)
            if i % 100 == 0:
                print(i, day, flush=True)
    inputs(roots, report)
    config = dict(
        days=days,
        groups=idx,
        width=len(names) + len(countries),
        hashes=report["hashes"],
        countries=countries,
    )
    (out / "cache.json").write_text(json.dumps(config))


PARAMS = dict(
    objective="regression",
    learning_rate=0.05,
    num_leaves=15,
    min_data_in_leaf=150,
    feature_fraction=0.2,
    bagging_fraction=0.35,
    bagging_freq=1,
    max_bin=15,
    deterministic=True,
    force_col_wise=True,
    enable_bundle=False,
    feature_pre_filter=False,
    verbosity=-1,
    num_threads=7,
    seed=709,
    bin_construct_sample_cnt=30000,
)
ROUNDS = 48
SAMPLE = 192


def training_sample(days):
    rng = np.random.default_rng(709)
    return np.stack(
        [d["offset"] + np.sort(rng.choice(d["n"], SAMPLE, replace=False)) for d in days]
    )


def layout(groups):
    # The two versions occupy the same physical slots in separate training matrices.
    base = groups["A"]
    order = base + [v for v in groups["C"] if v not in base]
    old = base + [v for v in groups["B"] if v not in base]
    masks = {name: [int(v in g) for v in order] for name, g in groups.items()}
    masks["B"] = masks["C"]
    return order, old, masks


def train_gap(x, y, weights, groups):
    from experiment import fit

    order, old, masks = layout(groups)
    results = []
    ridge = []
    for w in weights:
        scaled = x * np.sqrt(w[:, None]).astype("f")
        ridge.append(fit(scaled.T @ scaled, x.T @ (y * w), w.sum(), groups))
    datasets = {}
    for name, cols in (("new", order), ("old", old)):
        datasets[name] = lgb.Dataset(
            np.ascontiguousarray(x[:, cols]), label=y, params=PARAMS
        ).construct()
    for w in weights:
        for dataset in datasets.values():
            dataset.set_weight(w)
        for name, mask in masks.items():
            model = lgb.train(
                dict(PARAMS, feature_contri=mask),
                datasets["old" if name == "B" else "new"],
                num_boost_round=ROUNDS,
            )
            used = model.feature_importance()
            if used[np.array(mask) == 0].any():
                raise ValueError("Excluded feature selected")
            results.append((name, model, int(used[len(groups["A"]) :].sum())))
    return results, np.column_stack(ridge).astype("f")


def predict(models, coef, x, groups):
    order, old, _ = layout(groups)
    # Keep batches small enough for contiguous LightGBM input.
    new_x = np.ascontiguousarray(x[:, order])
    old_x = np.ascontiguousarray(x[:, old])
    trees = np.column_stack(
        [model.predict(old_x if name == "B" else new_x, num_threads=7) for name, model, _ in models]
    )
    return trees, x @ coef


def save_day(folder, day, src, pred, x, groups):
    centered = pred - pred.mean(axis=0)
    exposure = np.abs(x.T @ centered) / (np.sqrt(len(x)) * np.linalg.norm(centered, axis=0))
    peaks = np.array(
        [
            exposure[g, j].max()
            for j, g in enumerate(list(groups.values()) * (len(GAPS) * len(SEEDS)))
        ]
    )
    np.savez(folder / f"{day}.npz", tickers=src["tickers"], pred=pred, y=src["y"], peaks=peaks)


def run(cache, out):
    import time

    if out.exists():
        raise FileExistsError("Use a new private output directory")
    cfg = json.loads((cache / "cache.json").read_text())
    days = cfg["days"]
    groups = cfg["groups"]
    x = np.memmap(
        cache / "features.bin", mode="r", dtype="f", shape=(sum(d["n"] for d in days), cfg["width"])
    )
    sample = training_sample(days)
    sampled = np.ascontiguousarray(x[sample.ravel()])
    labels = []
    for day, idx in zip(days, sample, strict=True):
        with np.load(cache / (day["day"] + ".npz")) as src:
            labels.append(src["y"][idx - day["offset"]])
    labels = np.concatenate(labels)
    folders = [out / "lightgbm", out / "sample_ridge"]
    for folder in folders:
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    for start, end in FOLDS:
        marker = out / f"fold-{start}.json"
        fits = []
        models = []
        ridge = []
        for gap in GAPS:
            t = time.time()
            n = sum(date.fromisoformat(d["day"]) < cutoff(start, gap) for d in days)
            if (
                n == 0
                or n == len(days)
                or not date.fromisoformat(days[n - 1]["day"]) < cutoff(start, gap)
            ):
                raise ValueError("Invalid training window")
            w = np.repeat(np.array([d["block"] for d in days[:n]]).T, SAMPLE, axis=1)
            w /= w.mean(axis=1, keepdims=True)
            trees, coef = train_gap(sampled[: n * SAMPLE], labels[: n * SAMPLE], w, groups)
            models.extend(trees)
            ridge.append(coef)
            fits.append(
                dict(
                    start=start,
                    gap=gap,
                    last_train=days[n - 1]["day"],
                    train_dates=n,
                    revised_splits=[s for _, _, s in trees],
                )
            )
            print(start, gap, n, round(time.time() - t, 1), flush=True)
        coef = np.column_stack(ridge)
        test = [d for d in days if start <= int(d["day"][:4]) <= end]
        for i in range(0, len(test), 10):
            chunk = test[i : i + 10]
            first = chunk[0]["offset"]
            xx = x[first : first + sum(d["n"] for d in chunk)]
            preds = predict(models, coef, xx, groups)
            for d in chunk:
                k = d["offset"] - first
                sel = slice(k, k + d["n"])
                with np.load(cache / (d["day"] + ".npz")) as src:
                    for folder, p in zip(folders, preds, strict=True):
                        save_day(folder, d["day"], src, p[sel], xx[sel], groups)
        marker.write_text(json.dumps(fits))
        print("predicted", start, flush=True)
    for folder in folders:
        (folder / "run.json").write_text(
            json.dumps(
                dict(
                    hashes=cfg["hashes"],
                    sample=SAMPLE,
                    params=PARAMS,
                    rounds=ROUNDS,
                    fits=[
                        f
                        for start, _ in FOLDS
                        for f in json.loads((out / f"fold-{start}.json").read_text())
                    ],
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("baseline", "candidate", "report", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    from tempfile import TemporaryDirectory

    if args.out.exists():
        parser.error("Choose a new run directory")
    args.out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        cache = Path(tmp) / "cache"
        prepare([args.baseline, args.candidate], json.loads(args.report.read_text()), cache)
        run(cache, args.out)
