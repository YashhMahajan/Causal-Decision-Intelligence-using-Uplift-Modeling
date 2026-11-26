"""Causal-native evaluation on a randomized holdout: Qini/uplift curves, decile tables,
segment validation and policy value. All effects are treated-minus-control differences in means,
which are unbiased only because treatment was randomized."""
from __future__ import annotations

import numpy as np

_trapz = getattr(np, "trapezoid", None) or np.trapz  # numpy 1.x / 2.x


def _diff(y, t):
    """Treated-minus-control mean difference and its standard error."""
    t1, t0 = t == 1, t == 0
    n1, n0 = t1.sum(), t0.sum()
    if n1 < 2 or n0 < 2:
        return float("nan"), float("nan")
    d = y[t1].mean() - y[t0].mean()
    se = np.sqrt(y[t1].var(ddof=1) / n1 + y[t0].var(ddof=1) / n0)
    return float(d), float(se)


def incremental_curve(score, t, y, points: int = 101):
    """Expected incremental outcome (count scale) if we contact the top k% by `score`,
    k = 0..100. Estimated within each prefix as (mean_treated - mean_control) * prefix_size."""
    score, t, y = map(np.asarray, (score, t, y))
    n = len(score)
    order = np.argsort(-score, kind="stable")
    ts, ys = t[order].astype(float), y[order].astype(float)
    ct, cc = np.cumsum(ts), np.cumsum(1 - ts)
    cyt, cyc = np.cumsum(ys * ts), np.cumsum(ys * (1 - ts))
    idx = np.round(np.linspace(0, n, points)).astype(int)
    out = np.zeros(points)
    for j, m in enumerate(idx):
        if m == 0 or ct[m - 1] == 0 or cc[m - 1] == 0:
            continue
        out[j] = (cyt[m - 1] / ct[m - 1] - cyc[m - 1] / cc[m - 1]) * m
    return out


def prefix_sums(score, values, points: int = 101):
    """Running totals of each column of `values` over the top k% of customers by `score`,
    k = 0..100, using the same ordering and cut points as `incremental_curve`.
    Returns (counts, sums) with shapes (points,) and (points, n_columns)."""
    score = np.asarray(score)
    V = np.asarray(values, dtype=float)
    V = V[:, None] if V.ndim == 1 else V
    n = len(score)
    order = np.argsort(-score, kind="stable")
    cs = np.vstack([np.zeros((1, V.shape[1])), np.cumsum(V[order], axis=0)])
    idx = np.round(np.linspace(0, n, points)).astype(int)
    return idx, cs[idx]


def qini_coefficient(curve):
    """Area between the model curve and the random-targeting diagonal, as a share of the
    population (units: incremental outcomes per customer). Positive = beats random."""
    k = np.linspace(0, 1, len(curve))
    random = curve[-1] * k
    return float(np.trapezoid(curve - random, k))


def qini_bootstrap(score, t, y, n_boot: int = 200, seed: int = 0):
    """Bootstrap the Qini coefficient (per customer). Returns (coef, lo, hi, share_of_resamples_positive)."""
    score, t, y = map(np.asarray, (score, t, y))
    rng = np.random.default_rng(seed)
    n = len(score)
    base = qini_coefficient(incremental_curve(score, t, y)) / n
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        vals.append(qini_coefficient(incremental_curve(score[i], t[i], y[i])) / n)
    vals = np.array(vals)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return base, float(lo), float(hi), float((vals > 0).mean())


def decile_table(score, t, y, bins: int = 10):
    """Observed uplift in each score decile (decile 1 = highest predicted effect)."""
    score, t, y = map(np.asarray, (score, t, y))
    order = np.argsort(-score, kind="stable")
    rows = []
    for b, part in enumerate(np.array_split(order, bins), start=1):
        d, se = _diff(y[part].astype(float), t[part])
        rows.append({"decile": b, "n": int(len(part)), "pred": float(score[part].mean()),
                     "obs": d, "se": se})
    return rows


def segment_table(seg, names, tau, t, y):
    """Predicted vs observed effect inside each segment - the check that segments are real."""
    seg, tau, t, y = map(np.asarray, (seg, tau, t, y))
    rows = []
    for i, name in enumerate(names):
        m = seg == i
        d, se = _diff(y[m].astype(float), t[m]) if m.any() else (float("nan"), float("nan"))
        rows.append({"name": name, "n": int(m.sum()), "share": float(m.mean()),
                     "pred": float(tau[m].mean()) if m.any() else float("nan"),
                     "obs": d, "lo": d - 1.96 * se, "hi": d + 1.96 * se})
    return rows


def segment_assign(tau, p0, hi, lo=0.0):
    """0 Persuadables (predicted lift above `hi`), 3 Sleeping Dogs (predicted lift below `lo`),
    the rest have little incremental response: 1 Sure Things (baseline above their median),
    2 Lost Causes (baseline below it). Thresholds are explicit inputs, not hidden constants."""
    tau, p0 = np.asarray(tau), np.asarray(p0)
    seg = np.where(tau > hi, 0, np.where(tau < lo, 3, 1))
    mid = seg == 1
    if mid.any():
        seg[mid & (p0 < np.median(p0[mid]))] = 2
    return seg.astype(int)


SEGMENTS = ["Persuadables", "Sure Things", "Lost Causes", "Sleeping Dogs"]
