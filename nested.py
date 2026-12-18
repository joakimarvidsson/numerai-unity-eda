"""Full-row expanding-window LightGBM with nested selection on the control group."""

import argparse
import json
import time
from datetime import date
from pathlib import Path

import lightgbm as lgb
import numpy as np

from experiment import FOLDS, cutoff
from tree_experiment import PARAMS, layout, prepare

GAP = 20
YEARS = (2009, 2011) + tuple(a for a, _ in FOLDS)
LEAVES = (7, 15)
ROUNDS = (16, 32, 48)
SETTINGS = dict(
    PARAMS,
    bagging_fraction=1.0,
    bagging_freq=0,
    feature_fraction=0.06,
    learning_rate=0.09,
    min_data_in_leaf=500,
    bin_construct_sample_cnt=100000,
)


def window(days, start):
    return [d for d in days if date.fromisoformat(d["day"]) < cutoff(start, GAP)]


def load(cache):
    cfg = json.loads((cache / "cache.json").read_text())
    days = cfg["days"]
    x = np.memmap(
        cache / "features.bin", mode="r", dtype="f", shape=(sum(d["n"] for d in days), cfg["width"])
    )
    return cfg, days, x


def encode(cache, path):
    # Fit shared split thresholds once, strictly before the earliest inner fold.
    cfg, days, x = load(cache)
    base = cfg["groups"]["A"]
    train = window(days, 2025)
    first = sum(d["n"] for d in window(days, YEARS[0]))
    last = sum(d["n"] for d in train)
    target = []
    for d in train:
        with np.load(cache / (d["day"] + ".npz")) as src:
            target.append(src["y"])
    y = np.concatenate(target)
    if len(y) != last:
        raise ValueError("Unaligned training labels")

    def chunks(n):
        return [np.ascontiguousarray(x[i : min(i + 25000, n), base]) for i in range(0, n, 25000)]

    ref = lgb.Dataset(chunks(first), label=y[:first], params=SETTINGS).construct()
    print("reference", first, flush=True)
    ds = lgb.Dataset(chunks(last), label=y, reference=ref, params=SETTINGS).construct()
    print("encoded", ds.num_data(), ds.num_feature(), flush=True)
    ds.save_binary(str(path))


def prefix(ds, x, days, start, extra):
    train = window(days, start)
    n = sum(d["n"] for d in train)
    if n != days[len(train)]["offset"]:
        raise ValueError("Nonchronological training rows")
    data = ds.subset(range(n)).construct()
    if data.num_data() != n:
        raise ValueError("Lost training rows")
    weights = np.repeat([n / (len(train) * d["n"]) for d in train], [d["n"] for d in train])
    data.set_weight(weights)
    add = lgb.Dataset(
        np.take(x[:n], extra, axis=1),
        label=data.get_label(),
        params=SETTINGS,
        feature_name=[f"added{i}" for i in range(len(extra))],
    ).construct()
    data.add_features_from(add)
    if not np.allclose(data.get_weight() if data.get_weight() is not None else 1.0, weights):
        raise ValueError("Date weights changed during assembly")
    if data.num_feature() != ds.num_feature() + len(extra):
        raise ValueError("Missing inputs")
    return data


def fit(data, mask, leaves, rounds):
    model = lgb.train(
        dict(SETTINGS, num_leaves=leaves, feature_contri=mask), data, num_boost_round=rounds
    )
    if model.feature_importance()[np.array(mask) == 0].any():
        raise ValueError("Blocked input used")
    return model


def select(history, start):
    i = YEARS.index(start)
    if i < 2:
        raise ValueError("Need two inner windows")
    years = YEARS[i - 2 : i]
    if date(years[-1], 12, 31) >= cutoff(start, GAP):
        raise ValueError("Validation embargo overlap")
    means = np.mean([history[y] for y in years], axis=0)
    if means.shape != (len(LEAVES) * len(ROUNDS),) or not np.isfinite(means).all():
        raise ValueError("Missing inner scores")
    candidates = [(leaves, rounds) for leaves in LEAVES for rounds in ROUNDS]
    return candidates[int(np.argmax(means))], list(years), means.tolist()


def inner_scores(cache, root, start, days, x, cols, models):
    import pyarrow.parquet as pq

    from score_experiment import aligned, score

    split = "train" if start < 2019 else "validation"
    neutral = pq.ParquetFile(root / f"{split}_neutralizer.parquet")
    year = [d for d in days if int(d["day"][:4]) == start]
    scores = []
    for j in range(neutral.num_row_groups):
        if len(scores) == len(year):
            break
        day = year[len(scores)]
        if str(neutral.read_row_group(j, columns=["date"]).column(0)[0]) != day["day"]:
            continue
        t = neutral.read_row_group(j)
        if set(t.column("date").to_pylist()) != {day["day"]}:
            raise ValueError("Invalid date")
        with np.load(cache / (day["day"] + ".npz")) as src:
            idx = aligned(src["tickers"], t.column("numerai_ticker").to_numpy())
            z = np.column_stack(
                [
                    t.column(k).to_numpy()
                    for k in t.column_names
                    if k.startswith("neutralizer_column_")
                ]
            )[idx]
            data = np.ascontiguousarray(x[day["offset"] : day["offset"] + day["n"], cols])
            pred = np.column_stack(
                [m.predict(data, num_iteration=r, num_threads=7) for m in models for r in ROUNDS]
            )
            scores.append(score(pred, src["y"], z)[1])
    if len(scores) != len(year) or len(year) < 50:
        raise ValueError("Incomplete inner scores")
    return np.mean(scores, axis=0).tolist()


def run(cache, root, out):
    cfg, days, x = load(cache)
    ds = lgb.Dataset(str(cache / "train.lgb"), params=SETTINGS).construct()
    groups = cfg["groups"]
    new, old, masks = layout(groups)
    base = len(groups["A"])
    history = {}
    fits = []
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for start in YEARS:
        began = time.time()
        data = prefix(ds, x, days, start, new[base:])
        train = window(days, start)
        info = dict(
            start=start,
            gap=GAP,
            rows=data.num_data(),
            train_dates=len(train),
            last_train=train[-1]["day"],
        )
        print("training", info, flush=True)
        if start != 2025:
            controls = [fit(data, masks["A"], leaves, max(ROUNDS)) for leaves in LEAVES]
            history[start] = inner_scores(cache, root, start, days, x, new, controls)
            info["validation"] = history[start]
            print("inner", start, history[start], round(time.time() - began), flush=True)
        if start >= 2013:
            (leaves, rounds), years, means = select(history, start)
            info.update(leaves=leaves, rounds=rounds, inner_years=years, selection_scores=means)
            models = {}
            for g in "ACDE":
                if g == "A" and start != 2025:
                    models[g] = controls[LEAVES.index(leaves)]
                else:
                    models[g] = fit(data, masks[g], leaves, rounds)
            del data
            orig = prefix(ds, x, days, start, old[base:])
            models["B"] = fit(orig, masks["B"], leaves, rounds)
            del orig
            info["added_splits"] = {
                g: int(m.feature_importance(iteration=rounds)[base:].sum())
                for g, m in models.items()
            }
            print("selected", start, leaves, rounds, info["added_splits"], flush=True)
            test = [d for d in days if start <= int(d["day"][:4]) <= dict(FOLDS)[start]]
            for day in test:
                z = x[day["offset"] : day["offset"] + day["n"]]
                a, b = np.ascontiguousarray(z[:, new]), np.ascontiguousarray(z[:, old])
                pred = np.column_stack(
                    [
                        models[g].predict(b if g == "B" else a, num_iteration=rounds, num_threads=7)
                        for g in groups
                    ]
                )
                centered = pred - pred.mean(axis=0)
                exp = np.abs(z.T @ centered) / (np.sqrt(len(z)) * np.linalg.norm(centered, axis=0))
                peaks = np.array(
                    [exp[indices, j].max() for j, indices in enumerate(groups.values())]
                )
                with np.load(cache / (day["day"] + ".npz")) as src:
                    np.savez(
                        out / (day["day"] + ".npz"),
                        tickers=src["tickers"],
                        y=src["y"],
                        pred=pred,
                        peaks=peaks,
                    )
        else:
            del data
        fits.append(info)
        (out / f"{start}.json").write_text(json.dumps(info, indent=2))
        print("finished", start, round(time.time() - began), flush=True)
    (out / "run.json").write_text(
        json.dumps(
            dict(protocol="nested", hashes=cfg["hashes"], params=SETTINGS, fits=fits), indent=2
        )
    )


def compare_predictions(folder, ridge, holdout):
    from compare_models import read
    from experiment_metrics import circular_interval, paired, summary
    from score_experiment import save

    phase = "holdout" if holdout else "walk"
    trees = read(folder / f"{phase}-weekly.csv")
    baseline = {k: v for k, v in read(ridge / f"{phase}-weekly.csv").items() if k[1:3] == (GAP, 0)}
    if not trees or trees.keys() != baseline.keys():
        raise ValueError("Weekly model keys differ")
    for key in trees:
        for m in ("benchmark_corr", "benchmark_ncorr"):
            if not np.isclose(trees[key][m], baseline[key][m], rtol=0, atol=1e-8):
                raise ValueError("Different benchmark scores")
    windows = [(str(a), a, b) for a, b in FOLDS if (a == 2025) == holdout]
    if not holdout:
        windows.append(("pooled", 2013, 2024))
    results = []
    for fold, a, b in windows:
        for g in "ABCDE":
            keys = sorted(k for k in trees if k[-1] == g and a <= int(k[0][:4]) <= b)
            for metric in ("corr", "ncorr"):
                scores = np.array([trees[k][metric] for k in keys])
                for name, source, col in [
                    ("ridge", baseline, metric),
                    ("benchmark", trees, "benchmark_" + metric),
                ]:
                    ref = np.array([source[k][col] for k in keys])
                    lo, hi = circular_interval(scores - ref)
                    results.append(
                        dict(
                            fold=fold,
                            group=g,
                            metric=metric,
                            reference=name,
                            dates=len(keys),
                            tree_mean=float(scores.mean()),
                            reference_mean=float(ref.mean()),
                            reference_sharpe=summary(ref)["sharpe"],
                            **paired(scores, ref),
                            circular_low=lo,
                            circular_high=hi,
                        )
                    )
    save(folder / f"{phase}-contrasts.csv", results)


def check_reference(log, reference):
    if log["hashes"] != reference["hashes"]:
        raise ValueError("Ridge snapshot mismatch")
    for fit_info in log["fits"]:
        start = fit_info["start"]
        if start < 2013:
            continue
        matches = [r for r in reference["fits"] if r["start"] == start and r["gap"] == GAP]
        if len(matches) != 1 or any(
            fit_info[k] != matches[0][k] for k in ("train_dates", "last_train", "gap")
        ):
            raise ValueError("Ridge window mismatch")


def evaluate_all(root, folder, ridge):
    from score_experiment import aggregate, evaluate, save

    check_reference(
        json.loads((folder / "run.json").read_text()), json.loads((ridge / "run.json").read_text())
    )
    for holdout in (False, True):
        phase = "holdout" if holdout else "walk"
        rows = evaluate(root, folder, holdout)
        save(folder / f"{phase}-weekly.csv", rows)
        save(folder / f"{phase}-summary.csv", aggregate(rows))
        compare_predictions(folder, ridge, holdout)


if __name__ == "__main__":
    from tempfile import TemporaryDirectory

    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("baseline", "candidate", "report", "ridge", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh run directory")
    args.out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        cache = Path(tmp) / "cache"
        prepare(
            [args.baseline, args.candidate],
            json.loads(args.report.read_text()),
            cache,
            "2007-01-01",
        )
        encode(cache, cache / "train.lgb")
        run(cache, args.baseline, args.out)
    evaluate_all(args.baseline, args.out, args.ridge)
