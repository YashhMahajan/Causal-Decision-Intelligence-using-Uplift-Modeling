"""Uplift metrics on a randomized holdout, with bootstrap intervals.

Units are outcomes per customer, so a Qini of 0.001 means one extra outcome per 1,000 customers.

  curve(k)  incremental outcomes per customer if the top k share by score is contacted:
            (mean treated - mean control inside that prefix) * k
  AUUC      area under the curve
  random    the straight line from 0 to curve(1): contacting k at random
  Qini      AUUC minus the area under the random line (same definition as src/evaluation)
  uplift@k  treated-minus-control difference inside the top k

Intervals resample held-out customers with the model fixed. They cover evaluation noise, not the
extra variation from retraining on different data."""
from __future__ import annotations

import numpy as np

from src.evaluation.uplift_metrics import _diff

POINTS = 101
UPLIFT_AT = (10, 20, 30, 50)
_trapz = getattr(np, "trapezoid", None) or np.trapz


def rank_order(score, seed: int = 0) -> np.ndarray:
    """Highest score first. Ties are broken at random (seeded), never by file order."""
    perm = np.random.default_rng(seed).permutation(len(score))
    return perm[np.argsort(-np.asarray(score)[perm], kind="stable")]


def _curve(t, y, w):
    """t, y already in rank order; w are bootstrap counts."""
    n = len(t)
    cw = np.cumsum(w)
    ct = np.cumsum(w * t)
    cyt, cy = np.cumsum(w * t * y), np.cumsum(w * y)
    k = np.linspace(0, 1, POINTS)
    i = np.minimum(np.searchsorted(cw, np.round(k * cw[-1]), side="left"), n - 1)
    nt, nc = ct[i], cw[i] - ct[i]
    with np.errstate(divide="ignore", invalid="ignore"):
        d = cyt[i] / nt - (cy[i] - cyt[i]) / nc
    d = np.where((nt > 0) & (nc > 0), d, 0.0)
    d[0] = 0.0
    return d * k, d


def _ci(v):
    lo, hi = np.percentile(v, [2.5, 97.5], axis=0)
    return lo, hi


def evaluate(score, t, y, n_boot: int = 400, seed: int = 0) -> dict:
    score, t, y = np.asarray(score, float), np.asarray(t, float), np.asarray(y, float)
    n = len(t)
    if n < 100 or t.sum() < 2 or (1 - t).sum() < 2:
        raise ValueError("Not enough held-out customers in both groups to evaluate")
    o = rank_order(score, seed)
    s, t, y = score[o], t[o], y[o]
    c, d = _curve(t, y, np.ones(n))
    k = np.linspace(0, 1, POINTS)
    rng = np.random.default_rng(seed)
    C, D = np.empty((n_boot, POINTS)), np.empty((n_boot, POINTS))
    for b in range(n_boot):
        C[b], D[b] = _curve(t, y, np.bincount(rng.integers(0, n, n), minlength=n).astype(float))
    auuc, A = _trapz(c, k), _trapz(C, k, axis=1)
    q, Q = auuc - c[-1] / 2, A - C[:, -1] / 2
    (clo, chi), (alo, ahi), (qlo, qhi) = _ci(C), _ci(A), _ci(Q)
    ate, se = _diff(y, t)

    at = []
    for p in UPLIFT_AT:
        lo, hi = _ci(D[:, p])
        dlo, dhi = _ci(D[:, p] - D[:, -1])
        at.append({"k": p, "value": float(d[p]), "lo": float(lo), "hi": float(hi), "random": ate,
                   "gain": float(d[p] - d[-1]), "gain_lo": float(dlo), "gain_hi": float(dhi)})
    spread = float(s.std())
    flat = spread < 1e-9
    return {
        "n": n, "n_treated": int(t.sum()), "n_control": int(n - t.sum()), "n_boot": n_boot,
        "curve": c.tolist(), "curve_lo": clo.tolist(), "curve_hi": chi.tolist(),
        "ate": {"value": ate, "lo": ate - 1.96 * se, "hi": ate + 1.96 * se},
        "auuc": {"value": float(auuc), "lo": float(alo), "hi": float(ahi), "random": float(c[-1] / 2)},
        "qini": {"value": float(q), "lo": float(qlo), "hi": float(qhi), "p_positive": float((Q > 0).mean())},
        "uplift_at": at, "deciles": groups(s, t, y, 10), "bands": groups(s, t, y, 5),
        "flat": flat,
        "verdict": "unproven" if flat else "beats" if qlo > 0 else "worse" if qhi < 0 else "unproven",
    }


def groups(s, t, y, bins: int) -> list[dict]:
    """Predicted and measured lift in equal-sized score groups. Inputs in rank order."""
    out = []
    for b, part in enumerate(np.array_split(np.arange(len(s)), bins), 1):
        d, se = _diff(y[part], t[part])
        out.append({"group": b, "n": len(part), "n_treated": int(t[part].sum()), "pred": float(s[part].mean()),
                    "min_score": float(s[part].min()), "obs": d, "lo": d - 1.96 * se, "hi": d + 1.96 * se})
    return out


def arm_policy(arm, pick_arm, y, fixed: list[int], default: int, n_boot: int = 400, seed: int = 0) -> dict:
    """Is choosing an arm per customer better than one arm for everybody?

    Value of a policy = mean outcome of customers whose randomized arm happens to equal the arm the
    policy picks, minus the control mean. Unbiased because arms were assigned independently of X."""
    arm, pick_arm, y = np.asarray(arm), np.asarray(pick_arm), np.asarray(y, float)
    n = len(arm)
    masks = {"policy": arm == pick_arm, **{f: arm == f for f in fixed}}

    def values(w):
        base = np.average(y[arm == 0], weights=w[arm == 0])
        return np.array([np.average(y[m], weights=w[m]) - base for m in masks.values()])

    v = values(np.ones(n))
    rng = np.random.default_rng(seed)
    B = np.array([values(np.bincount(rng.integers(0, n, n), minlength=n).astype(float)) for _ in range(n_boot)])
    lo, hi = _ci(B)
    j = 1 + fixed.index(default)
    glo, ghi = _ci(B[:, 0] - B[:, j])
    return {"policy": {"value": float(v[0]), "lo": float(lo[0]), "hi": float(hi[0])},
            "fixed": [{"arm": f, "value": float(v[i]), "lo": float(lo[i]), "hi": float(hi[i])}
                      for i, f in enumerate(fixed, 1)],
            "default": default,
            "gain": {"value": float(v[0] - v[j]), "lo": float(glo), "hi": float(ghi)}}
