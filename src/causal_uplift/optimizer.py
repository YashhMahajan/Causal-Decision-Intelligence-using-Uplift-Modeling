"""Turns scores into a contact list under a budget, and prices it.

Contacting customer i is expected to earn  value * lift_i - cost.  Every contact costs the same, so
taking customers in order of estimated lift, while that is positive and the budget lasts, gives the
highest expected profit. The list uses predictions only. Its profit is then measured on held-out
customers, by comparing contacted with not-contacted people inside the selection."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import data as D
from . import metrics as M
from . import store
from .scoring import _arm_name

N_BOOT = 1000
MIN_GROUP = 30


def _number(v, name, lo=0.0, strict=False):
    try:
        v = float(v)
    except (TypeError, ValueError):
        raise D.InputError(f"{name} must be a number") from None
    if not math.isfinite(v) or v < lo or (strict and v <= lo):
        raise D.InputError(f"{name} must be {'more than' if strict else 'at least'} {lo:g}")
    return v


def choose(score, cost: float, value: float, budget: float, seed: int = D.SEED):
    """Returns (positions to contact, best first; what stopped the list)."""
    score = np.asarray(score, float)
    order = M.rank_order(score, seed)
    worth = int((value * score - cost > 0).sum())
    afford = len(score) if cost == 0 else min(len(score), int(math.floor(budget / cost + 1e-9)))
    n = min(worth, afford)
    limit = "budget" if afford < worth else "profit" if worth < len(score) else "audience"
    return order[:n], limit


def measure(sel, t, y, n_boot: int = N_BOOT, seed: int = D.SEED) -> dict | None:
    """Lift per contact inside the selection, and against the whole group (= random targeting)."""
    sel, t, y = np.asarray(sel, float), np.asarray(t, float), np.asarray(y, float)
    if min((sel * t).sum(), (sel * (1 - t)).sum()) < MIN_GROUP:
        return None
    parts = np.column_stack([sel * t, sel * t * y, sel * (1 - t), sel * (1 - t) * y, t, t * y, 1 - t, (1 - t) * y])

    def lifts(s):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.array([s[1] / s[0] - s[3] / s[2], s[5] / s[4] - s[7] / s[6]])
    d, ate = lifts(parts.sum(0))
    rng, n = np.random.default_rng(seed), len(t)
    B = np.array([lifts(np.bincount(rng.integers(0, n, n), minlength=n) @ parts) for _ in range(n_boot)])
    B = B[np.isfinite(B).all(1)]

    def ci(v):
        return [float(a) for a in np.percentile(v, [2.5, 97.5])]
    return {"lift": float(d), "lift_ci": ci(B[:, 0]), "ate": float(ate), "ate_ci": ci(B[:, 1]),
            "gain": float(d - ate), "gain_ci": ci(B[:, 0] - B[:, 1]),
            "n_treated": int((sel * t).sum()), "n_control": int((sel * (1 - t)).sum())}


def plan(body: dict) -> dict:
    ds = body.get("dataset")
    info = D.dataset(ds)
    cost = _number(body.get("cost"), "Contact cost")
    value = _number(body.get("value"), "Value per result", strict=True)
    budget = _number(body.get("budget"), "Budget")
    audience = body.get("audience") or "holdout"
    if audience == "holdout":
        run = store.active_run(ds)
        meta = None
    else:
        meta = store.score_meta(audience)
        if meta["dataset"] != ds:
            raise D.InputError("That scored file belongs to another dataset")
        run = store.run(meta["run"])
    c, m = run["config"], run["metrics"]
    held = store.test_scores(c["id"])
    if meta is None:
        aud = held
        ids, score, arm = held["id"].to_numpy(), held["score"].to_numpy(), held["arm"].to_numpy()
        arm = np.array([_arm_name(ds, a) for a in arm])
    else:
        aud = pd.read_csv(store.scores_file(audience), dtype={"customer_id": str}, keep_default_na=False, na_values={"estimated_lift": [""]})
        aud = aud[aud["status"] == "scored"]
        if aud.empty:
            raise D.InputError("That file has no scored customers")
        ids, score, arm = aud["customer_id"].to_numpy(), aud["estimated_lift"].to_numpy(float), aud["recommended_contact"].to_numpy()
    N = len(score)
    pick, limit = choose(score, cost, value, budget)
    n = len(pick)

    # Same customers when the audience is the holdout; otherwise held-out customers above the cut-off score.
    if meta is None:
        sel = np.zeros(N, bool)
        sel[pick] = True
    else:
        sel = held["score"].to_numpy() >= score[pick[-1]] if n else np.zeros(len(held), bool)
    k = held["measurable"].to_numpy()
    t, y = held["treated"].to_numpy()[k], held["y"].to_numpy()[k]
    ms = measure(sel[k], t, y) if n else None

    def money(lift, size=n):
        return size * (value * lift - cost)
    res = {"n": n, "audience": N, "limit": limit, "spend": n * cost, "cutoff": float(score[pick[-1]]) if n else None,
           "estimate": {"lift": float(score[pick].mean()) if n else 0.0, "results": float(score[pick].sum()),
                        "profit": float((value * score[pick] - cost).sum())}, "measured": None}
    if ms:
        res["measured"] = {
            **ms, "results": n * ms["lift"], "results_ci": [n * v for v in ms["lift_ci"]],
            "profit": money(ms["lift"]), "profit_ci": [money(v) for v in ms["lift_ci"]],
            "random_profit": money(ms["ate"]), "random_ci": [money(v) for v in ms["ate_ci"]],
            "gain_profit": n * value * ms["gain"], "gain_profit_ci": [n * value * v for v in ms["gain_ci"]],
            "everyone_profit": money(ms["ate"], N), "everyone_ci": [money(v, N) for v in ms["ate_ci"]], "everyone_cost": N * cost}
        lo, hi = res["measured"]["profit_ci"]
        res["verdict"] = {
            "profit": "profit" if lo > 0 else "loss" if hi < 0 else "unclear",
            "random": "same" if n == N else "beats" if ms["gain_ci"][0] > 0 else "worse" if ms["gain_ci"][1] < 0 else "unproven"}
    share = np.linspace(0, 1, M.POINTS)
    cs = np.concatenate([[0.0], np.cumsum(score[M.rank_order(score, D.SEED)])])
    at = np.round(share * N).astype(int)
    res["curve"] = {"estimate": (value * cs[at] - cost * at).tolist()}
    if meta is None:
        res["curve"].update({a: (N * (value * np.array(m[b]) - cost * share)).tolist()
                             for a, b in (("measured", "curve"), ("lo", "curve_lo"), ("hi", "curve_hi"))})
    out = info["outcomes"][c["outcome"]]
    table = pd.DataFrame({"rank": np.arange(1, n + 1), "customer_id": ids[pick], "contact": arm[pick],
                          "estimated_lift": score[pick], "expected_profit": value * score[pick] - cost})
    rec = store.save_decision({
        "dataset": ds, "run": c["id"], "version": c["version"], "learner": c["learner"], "outcome": c["outcome"],
        "outcome_label": out["label"], "outcome_kind": out["kind"], "contrast": c["contrast"], "mode": c["mode"],
        "audience": "Held-out experiment customers" if meta is None else meta["file"], "audience_id": audience,
        "inputs": {"cost": cost, "value": value, "budget": budget}, "result": res,
        "model": {"verdict": m["verdict"], "qini": m["qini"], "data_hash": c["data_hash"]}}, table)
    return {"decision": rec, "top": table.head(50).to_dict("records")}
