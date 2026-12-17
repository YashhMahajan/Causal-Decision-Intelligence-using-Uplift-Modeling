"""Observed contacted-versus-control lift inside customer segments. No model is involved."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import data as D

ALPHA = 0.05
MIN_EVENTS = 10
MIN_ARM = 100


def _bands(v, edges, names):
    return pd.Categorical.from_codes(np.digitize(v, edges), names, ordered=True)


def _age(df):
    v = _bands(df["age"], [25, 35, 45, 55, 65], ["Under 25", "25 to 34", "35 to 44", "45 to 54", "55 to 64", "65 and over"])
    v = v.add_categories(["Unknown"])
    v[df["age_invalid"].to_numpy() == 1] = "Unknown"
    return v


def _onehot(prefix, names):
    return lambda df: pd.Categorical(np.array(list(names.values()))[df[[f"{prefix}_{k}" for k in names]].to_numpy().argmax(1)],
                                     list(names.values()))


_GENDER = _onehot("gender", {"F": "Female", "M": "Male", "unknown": "Unknown"})
_GCOLS = ["gender_F", "gender_M", "gender_unknown"]
# name -> (label, columns, function). Bands are fixed in advance, never tuned on outcomes.
DIMS = {
    "hillstrom": {
        "recency": ("Months since last purchase", ["recency"], lambda d: _bands(d["recency"], [4, 7, 10], ["1 to 3", "4 to 6", "7 to 9", "10 to 12"])),
        "history": ("Spent in past 12 months", ["history"], lambda d: _bands(d["history"], [100, 200, 350, 500, 750], ["Under $100", "$100 to $200", "$200 to $350", "$350 to $500", "$500 to $750", "$750 and over"])),
        "bought": ("Bought before", ["mens", "womens"], lambda d: pd.Categorical(np.select([d["mens"] * d["womens"] == 1, d["mens"] == 1], ["Both", "Men's only"], "Women's only"), ["Men's only", "Women's only", "Both"])),
        "newbie": ("Customer age", ["newbie"], lambda d: pd.Categorical(np.where(d["newbie"] == 1, "New this year", "Existing"), ["New this year", "Existing"])),
        "channel": ("Usual channel", ["channel_Web", "channel_Phone", "channel_Multichannel"], _onehot("channel", {"Web": "Web", "Phone": "Phone", "Multichannel": "Multichannel"})),
        "area": ("Area", ["zip_code_Urban", "zip_code_Suburban", "zip_code_Rural"], _onehot("zip_code", {"Urban": "Urban", "Suburban": "Suburban", "Rural": "Rural"})),
    },
    "x5": {
        "age": ("Age", ["age", "age_invalid"], _age),
        "gender": ("Gender", _GCOLS, _GENDER),
        "tenure": ("Time with loyalty card", ["tenure_days"], lambda d: _bands(d["tenure_days"], [182, 365, 547], ["Under 6 months", "6 to 12 months", "12 to 18 months", "Over 18 months"])),
        "redeemed": ("Redeemed points before", ["has_redeemed_pre"], lambda d: pd.Categorical(np.where(d["has_redeemed_pre"] == 1, "Yes", "No"), ["Yes", "No"])),
    },
    "lenta": {
        "age": ("Age", ["age", "age_invalid"], _age),
        "gender": ("Gender", _GCOLS, _GENDER),
        "tenure": ("Time since registration", ["months_from_register"], lambda d: _bands(d["months_from_register"], [12, 36, 72], ["Under 1 year", "1 to 3 years", "3 to 6 years", "Over 6 years"])),
        "format": ("Main store format", ["main_format"], lambda d: pd.Categorical(np.where(d["main_format"] == 1, "Format 1", "Format 0"), ["Format 0", "Format 1"])),
    },
}


@lru_cache(maxsize=4)
def _frame(ds, stamp):
    info = D.DATASETS[ds]
    cols = sorted({c for _, cs, _ in DIMS[ds].values() for c in cs}) + list(info["outcomes"]) + [info["arm_col"]]
    df = pd.concat([pd.read_parquet(D.files(ds)[s], columns=cols) for s in ("train", "test")], ignore_index=True)
    out = pd.DataFrame({k: f(df) for k, (_, _, f) in DIMS[ds].items()})
    for o in info["outcomes"]:
        out["y:" + o] = df[o].astype(float)
    out["arm"] = df[info["arm_col"]].astype(str).map({a: i for i, a in enumerate(info["arms"])}).astype(int)
    return out


def holm(p) -> np.ndarray:
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o])
    out = np.empty(len(p))
    out[o] = np.minimum(adj, 1)
    return out


def _stats(y, t):
    n1, n0 = int(t.sum()), int(len(t) - t.sum())
    if n1 < 2 or n0 < 2:
        return n1, n0, np.nan, np.nan, np.nan, np.nan
    a, b = y[t == 1], y[t == 0]
    return n1, n0, a.mean(), b.mean(), a.mean() - b.mean(), np.sqrt(a.var(ddof=1) / n1 + b.var(ddof=1) / n0)


def _p(d, se):
    return float(2 * norm.sf(abs(d / se))) if se and np.isfinite(se) and se > 0 else 1.0


def compare(y, t, keys, names, binary: bool) -> list[dict]:
    """keys: segment code per customer. Adjusts for every segment in the list together."""
    rows = []
    for dim, code, label in names:
        m = keys[dim] == code
        n1, n0, r1, r0, d, se = _stats(y[m], t[m])
        _, _, _, _, dr, ser = _stats(y[~m], t[~m])
        ev = []
        for g in (y[m & (t == 1)], y[m & (t == 0)]):
            pos = int((g > 0).sum())
            ev.append(min(pos, len(g) - pos) if binary else pos)
        rows.append({"dim": dim, "label": label, "n": int(m.sum()), "n_treated": n1, "n_control": n0, "treated": r1, "control": r0,
                     "lift": d, "lo": d - 1.96 * se, "hi": d + 1.96 * se, "p": _p(d, se),
                     "vs_rest": d - dr, "p_rest": _p(d - dr, np.hypot(se, ser)),
                     "small": min(n1, n0) < MIN_ARM or min(ev) < MIN_EVENTS, "events": min(ev)})
    for r, a, b in zip(rows, holm([r["p"] for r in rows]), holm([r["p_rest"] for r in rows])):
        r["p_adj"], r["p_rest_adj"] = float(a), float(b)
        r["flag"] = ("small" if r["small"] else "effect" if a < ALPHA else "chance" if r["p"] < ALPHA else "none")
        r["differs"] = bool(b < ALPHA and not r["small"])
        r["differs_raw"] = bool(r["p_rest"] < ALPHA and not r["differs"] and not r["small"])
    return rows


def explore(ds: str, outcome: str, contrast: str, dim: str = "all", cross: str = "") -> dict:
    o, c = D.outcome(ds, outcome), D.contrast(ds, contrast)
    if c.get("multi"):
        raise D.InputError("Pick one email to compare with no email")
    dims = DIMS[ds]
    if dim != "all" and dim not in dims:
        raise D.InputError(f"Unknown segment '{dim}'")
    if cross and (cross not in dims or dim == "all" or cross == dim):
        raise D.InputError("Pick two different attributes to combine")
    D.require(ds)
    df = _frame(ds, D._stamp(ds))
    df = df[(df["arm"] == 0) | df["arm"].isin(D.arm_indices(ds, contrast))]
    y, t = df["y:" + outcome].to_numpy(), (df["arm"] > 0).astype(int).to_numpy()
    keys, names = {}, []
    if cross:
        a, b = df[dim].cat, df[cross].cat
        keys[dim] = a.codes.to_numpy().astype(int) * len(b.categories) + b.codes.to_numpy()
        names = [(dim, i * len(b.categories) + j, f"{u} · {v}") for i, u in enumerate(a.categories) for j, v in enumerate(b.categories)]
    else:
        for k in (dims if dim == "all" else [dim]):
            keys[k] = df[k].cat.codes.to_numpy()
            names += [(k, i, str(v)) for i, v in enumerate(df[k].cat.categories)]
    names = [x for x in names if (keys[x[0]] == x[1]).any()]
    rows = compare(y, t, keys, names, o["kind"] == "binary")
    n1, n0, r1, r0, d, se = _stats(y, t)
    return {"rows": rows, "dims": {k: v[0] for k, v in dims.items()}, "kind": o["kind"], "comparisons": len(rows),
            "overall": {"n_treated": n1, "n_control": n0, "treated": r1, "control": r0, "lift": d, "lo": d - 1.96 * se, "hi": d + 1.96 * se}}
