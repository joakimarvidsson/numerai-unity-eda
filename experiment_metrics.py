"""Weekly Numerai diagnostics for aligned, chronologically ordered scores."""

from functools import lru_cache
from statistics import NormalDist

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _vector(values: ArrayLike) -> NDArray[np.float64]:
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty finite vector")
    return x


@lru_cache(maxsize=32)
def _gaussian_grid(n: int) -> NDArray[np.float64]:
    # Twice the average rank is integral, including for ties of even size.
    inverse = NormalDist().inv_cdf
    return np.fromiter((inverse(i / (2 * n)) for i in range(1, 2 * n)), dtype=float)


def corr(pred: ArrayLike, y: ArrayLike) -> float:
    """One complete era, following https://docs.numer.ai/numerai-tournament/scoring/correlation-corr."""
    p, t = _vector(pred), _vector(y)
    if p.size != t.size or np.ptp(p) == 0 or np.ptp(t) == 0:
        raise ValueError("CORR requires aligned, nonconstant predictions and labels")
    _, indices, counts = np.unique(p, return_inverse=True, return_counts=True)
    grid_indices = 2 * np.cumsum(counts) - counts - 1
    z = _gaussian_grid(p.size)[grid_indices[indices]]
    centered = t - t.mean()
    return float(
        np.corrcoef(np.sign(z) * abs(z) ** 1.5, np.sign(centered) * abs(centered) ** 1.5)[0, 1]
    )


def summary(scores: ArrayLike) -> dict[str, float | None]:
    """Weekly population Sharpe, positive additive drawdown and worst 52-week mean."""
    x = _vector(scores)
    path = np.r_[0.0, x.cumsum()]
    return {
        "mean": float(x.mean()),
        "sharpe": float(x.mean() / x.std()) if np.ptp(x) else None,
        "max_drawdown": float((np.maximum.accumulate(path) - path).max()),
        "worst_52": float(((path[52:] - path[:-52]) / 52).min()) if x.size >= 52 else None,
    }


def paired(scores: ArrayLike, baseline: ArrayLike, seed: int = 907) -> dict[str, float | None]:
    """Paired 95% percentile interval from 2,000 overlapping 20-week block resamples."""
    a, b = _vector(scores), _vector(baseline)
    if a.size != b.size:
        raise ValueError("Align both score series on identical dates before resampling")
    diff = a - b
    n = diff.size
    block = 20
    low = high = None
    if n > block:
        rng = np.random.default_rng(seed)
        starts = rng.integers(0, n - block + 1, size=(2000, (n + block - 1) // block))
        # Sum blocks directly, truncating the final block to the original length.
        path = np.r_[0.0, diff.cumsum()]
        ends = starts + block
        ends[:, -1] -= (-n) % block
        draws = (path[ends] - path[starts]).sum(axis=1) / n
        low, high = map(float, np.quantile(draws, [0.025, 0.975]))
    return {
        "mean_delta": float(diff.mean()),
        "win_rate": float((diff > 0).mean()),
        "ci_low": low,
        "ci_high": high,
    }


def circular_interval(deltas: ArrayLike, block: int = 20) -> tuple[float, float]:
    """Edge-balanced sensitivity check with 5,000 paired circular block replicates."""
    d = _vector(deltas)
    n = d.size
    if block < 1 or block >= n:
        raise ValueError("Invalid block length")
    starts = np.random.default_rng(231).integers(n, size=(5000, (n + block - 1) // block))
    seq = (starts[:, :, None] + np.arange(block)).reshape(len(starts), -1)[:, :n] % n
    low, high = np.quantile(d[seq].mean(axis=1), [0.025, 0.975])
    return float(low), float(high)
