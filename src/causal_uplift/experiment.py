"""Planning and checking experiments: sample size, power, sample ratio mismatch, balance, overlap."""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import chi2, norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import data as D

SRM_ALPHA = 0.001
SMD_FLAG = 0.10                    # same threshold as causal_prep.config
DIAG_ROWS = 60_000


def _num(body, key, name, lo, hi):
    try:
        v = float(body.get(key))
    except (TypeError, ValueError):
        raise D.InputError(f"{name} must be a number") from None
    if not (lo < v < hi):
        raise D.InputError(f"{name} must be between {lo:g} and {hi:g}")
    return v


def _sds(p0, mde, share):
    """(pooled, unpooled) standard deviation of the difference, times sqrt(total sample)."""
    p1 = p0 + mde
    pbar = share * p1 + (1 - share) * p0
    return (math.sqrt(pbar * (1 - pbar) * (1 / share + 1 / (1 - share))),
            math.sqrt(p1 * (1 - p1) / share + p0 * (1 - p0) / (1 - share)))


def power(p0, mde, share, n, alpha=0.05):
    """Two-sided two-proportion z-test. n is the total sample."""
    s0, s1 = _sds(p0, mde, share)
    return float(norm.cdf((abs(mde) * math.sqrt(n) - norm.isf(alpha / 2) * s0) / s1)) if s1 else 1.0


def sample_size(p0, mde, share, pw=0.8, alpha=0.05):
    s0, s1 = _sds(p0, mde, share)
    n = ((norm.isf(alpha / 2) * s0 + norm.ppf(pw) * s1) / abs(mde)) ** 2
    t, c = math.ceil(n * share - 1e-9), math.ceil(n * (1 - share) - 1e-9)
    return {"treated": t, "control": c, "total": t + c}


def detectable(p0, share, n, pw=0.8, alpha=0.05):
    lo, hi = 1e-9, 1 - p0 - 1e-9
    if power(p0, hi, share, n, alpha) < pw:
        return None
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if power(p0, mid, share, n, alpha) >= pw else (mid, hi)
    return hi


def plan_test(body: dict) -> dict:
    p0 = _num(body, "baseline", "Baseline rate", 0, 1)
    share = _num(body, "share", "Share contacted", 0, 1)
    alpha = _num(body, "alpha", "Significance level", 0, 0.5)
    pw = _num(body, "power", "Power", 0.05, 1)
    mde = _num(body, "mde", "Smallest lift worth finding", -1, 1)
    if mde == 0 or not 0 < p0 + mde < 1:
        raise D.InputError("Baseline plus lift must stay between 0% and 100%, and the lift can't be zero")
    need = sample_size(p0, mde, share, pw, alpha)
    out = {"need": need}
    top = need["total"] * 2
    if body.get("n") not in (None, ""):
        n = _num(body, "n", "Customers available", 19, 1e10)
        out["have"] = {"n": n, "power": power(p0, mde, share, n, alpha), "detectable": detectable(p0, share, n, pw, alpha)}
        top = max(top, min(n * 1.1, top * 5))
    xs = np.linspace(top / 60, top, 60)
    out["curve"] = {"n": xs.tolist(), "power": [power(p0, mde, share, x, alpha) for x in xs]}
    return out


def srm(body: dict) -> dict:
    """Chi-square test that the group sizes match the planned split."""
    try:
        obs = np.array([float(v) for v in body["counts"]])
        plan = np.array([float(v) for v in body["ratio"]])
    except (KeyError, TypeError, ValueError):
        raise D.InputError("Enter a number for every group size and planned share") from None
    if len(obs) != len(plan) or len(obs) < 2:
        raise D.InputError("Enter at least two groups, each with a planned share")
    if not np.isfinite(obs).all() or (obs < 0).any() or (obs % 1 != 0).any() or obs.sum() < 1:
        raise D.InputError("Group sizes must be whole numbers of 0 or more")
    if not np.isfinite(plan).all() or (plan <= 0).any():
        raise D.InputError("Planned shares must be more than 0")
    exp = plan / plan.sum() * obs.sum()
    if exp.min() < 5:
        raise D.InputError("Too few customers for this check: each group should expect at least 5")
    x2 = float(((obs - exp) ** 2 / exp).sum())
    p = float(chi2.sf(x2, len(obs) - 1))
    return {"expected": exp.tolist(), "observed": obs.tolist(), "chi2": x2, "p": p, "mismatch": p < SRM_ALPHA, "alpha": SRM_ALPHA}


def arm_counts(ds: str) -> dict:
    import pandas as pd
    D.require(ds)
    info = D.DATASETS[ds]
    vc = sum(pd.read_parquet(D.files(ds)[s], columns=[info["arm_col"]])[info["arm_col"]].astype(str).value_counts()
             .reindex(info["arms"], fill_value=0) for s in ("train", "test"))
    return {"names": [info["arm_names"][a] for a in info["arms"]], "counts": [int(vc[a]) for a in info["arms"]], "ratio": info["design"]}


def balance(ds: str, contrast: str, progress=None) -> dict:
    """Covariate balance and propensity overlap on the training split."""
    if D.contrast(ds, contrast).get("multi"):
        raise D.InputError("Pick one email to compare with no email")
    if progress:
        progress.start("load")
    d = D.load(ds, "quick" if D.DATASETS[ds]["quick"] else "full")
    m = (d.train.arm == 0) | np.isin(d.train.arm, D.arm_indices(ds, contrast))
    X, t = d.train.X[m].astype(float), (d.train.arm[m] > 0).astype(int)
    if len(t) > DIAG_ROWS:
        i = np.random.default_rng(D.SEED).choice(len(t), DIAG_ROWS, replace=False)
        Xp, tp = X[i], t[i]
    else:
        Xp, tp = X, t
    if progress:
        progress.done("load", None, f"{len(t):,} customers")
        progress.start("smd")
    a, b = X[t == 1], X[t == 0]
    sd = np.sqrt((a.var(0, ddof=1) + b.var(0, ddof=1)) / 2)
    smd = np.divide(a.mean(0) - b.mean(0), sd, out=np.zeros(len(sd)), where=sd > 0)
    if progress:
        progress.done("smd", None, f"Largest gap {np.abs(smd).max():.3f}")
        progress.start("propensity")
    ps = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)), Xp, tp, cv=5, method="predict_proba")[:, 1]
    auc = float(roc_auc_score(tp, ps))
    if progress:
        progress.done("propensity", None, f"AUC {auc:.3f}")
    lo, hi = np.percentile(ps, [0.1, 99.9])
    pad = max((hi - lo) * 0.05, 0.005)
    edges = np.linspace(max(0, lo - pad), min(1, hi + pad), 31)
    cl = np.clip(ps, edges[0], edges[-1])
    hist = [(np.histogram(cl[tp == g], edges)[0] / (tp == g).sum()).tolist() for g in (1, 0)]
    o = np.argsort(-np.abs(smd))
    ok = bool(np.abs(smd).max() < SMD_FLAG and 0.45 <= auc <= 0.55)
    return {"features": [{"name": d.features[i], "smd": float(smd[i]), "treated": float(a[:, i].mean()), "control": float(b[:, i].mean())} for i in o],
            "flag_at": SMD_FLAG, "n_flagged": int((np.abs(smd) > SMD_FLAG).sum()), "auc": auc, "ok": ok, "n": len(t), "n_propensity": len(tp),
            "share_treated": float(t.mean()), "outside": float(((ps < 0.01) | (ps > 0.99)).mean()), "edges": edges.tolist(),
            "hist_treated": hist[0], "hist_control": hist[1], "sampled": d.mode == "quick"}
