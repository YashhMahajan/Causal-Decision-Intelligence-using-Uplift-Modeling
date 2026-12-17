"""One training run, from prepared data to a saved, versioned model."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import data as D
from . import metrics as M
from . import store
from src.learners import meta
from .models import LEARNERS, UpliftModel

STAGES = [
    ("load", "Load the prepared data"),
    ("validate", "Fit on three quarters of train, check on the rest"),
    ("fit", "Fit the final model on all training customers"),
    ("score", "Score every held-out customer"),
    ("evaluate", "Measure lift on held-out customers"),
    ("save", "Save the model, settings and metrics"),
]


class Cancelled(Exception):
    pass


class Progress:
    """Default listener: does nothing. The server passes one that the browser can watch."""

    def start(self, stage): ...
    def done(self, stage, ms, detail): ...
    def note(self, stage, detail): ...


def check_config(cfg: dict) -> dict:
    ds = cfg.get("dataset")
    info = D.dataset(ds)
    out = {"dataset": ds, "outcome": cfg.get("outcome") or info["primary"], "contrast": cfg.get("contrast") or "any",
           "learner": cfg.get("learner") or "T", "mode": cfg.get("mode") or ("quick" if info["quick"] else "full")}
    D.outcome(ds, out["outcome"])
    D.contrast(ds, out["contrast"])
    if out["learner"] not in LEARNERS:
        raise D.InputError(f"Unknown learner '{out['learner']}'. Choose S, T or X.")
    if out["mode"] not in ("full", "quick") or (out["mode"] == "quick" and not info["quick"]):
        raise D.InputError(f"Mode '{out['mode']}' is not available for {info['title']}")
    D.require(ds)
    return out


def _evaluation_arrays(split: D.Split, groups: list[list[int]], pred: dict, y):
    """Customers usable for measuring the model's plan: control, plus those whose randomized arm is
    the one the model picks. With 1:1:1 arms that keeps a random two thirds, whatever the picks are."""
    treated = np.zeros(len(split), bool)
    for g, arms in enumerate(groups):
        treated |= (pred["pick"] == g) & np.isin(split.arm, arms)
    keep = treated | (split.arm == 0)
    return keep, treated[keep].astype(int), y[keep]


def train(cfg: dict, progress: Progress | None = None, n_boot: int = 400) -> dict:
    cfg = check_config(cfg)
    pr = progress or Progress()
    ds, info = cfg["dataset"], D.DATASETS[cfg["dataset"]]
    kind = D.outcome(ds, cfg["outcome"])["kind"]
    multi = bool(D.contrast(ds, cfg["contrast"]).get("multi"))
    arms = D.arm_indices(ds, cfg["contrast"])
    groups = [[a] for a in arms] if multi else [arms]
    timings = {}

    def stage(name, fn):
        pr.start(name)
        t0 = time.perf_counter()
        out, detail = fn()
        timings[name] = round((time.perf_counter() - t0) * 1000)
        pr.done(name, timings[name], detail)
        return out

    def _load():
        d = D.load(ds, cfg["mode"])
        part = f" (sample of {d.n_train_total:,})" if cfg["mode"] == "quick" else ""
        return d, f"{len(d.train):,} training customers{part}, {len(d.test):,} held out, {len(d.features)} features"
    d = stage("load", _load)
    y, yte = d.train.y[cfg["outcome"]], d.test.y[cfg["outcome"]]

    def fit(X, arm, yy, name):
        def told(i):
            if len(groups) > 1:
                pr.note(name, f"{i} of {len(groups)} emails fitted")
        return UpliftModel(cfg["learner"], kind, groups).fit(X, arm, yy, told)

    def _validate():
        strata = np.char.add(d.train.arm.astype(str), (y > 0).astype(int).astype(str))
        a, b = train_test_split(np.arange(len(y)), test_size=0.25, random_state=D.SEED, stratify=strata)
        part = d.train.take(b)
        p = fit(d.train.X[a], d.train.arm[a], y[a], "validate").predict(part.X)
        keep, t, yy = _evaluation_arrays(part, groups, p, y[b])
        e = M.evaluate(p["tau"][keep], t, yy, n_boot=n_boot, seed=D.SEED)
        return {k: e[k] for k in ("n", "qini", "auuc", "ate", "verdict")}, f"Validation customers: {len(b):,}"
    val = stage("validate", _validate)

    model = stage("fit", lambda: (fit(d.train.X, d.train.arm, y, "fit"), f"{cfg['learner']}-learner on {len(y):,} customers"))

    def _score():
        p = model.predict(d.test.X)
        return p, f"{len(d.test):,} customers scored"
    pred = stage("score", _score)

    def _evaluate():
        keep, t, yy = _evaluation_arrays(d.test, groups, pred, yte)
        e = M.evaluate(pred["tau"][keep], t, yy, n_boot=n_boot, seed=D.SEED)
        e["validation"] = val
        e["mean_predicted"] = float(pred["tau"].mean())
        e["calibrated"] = bool(e["ate"]["lo"] <= e["mean_predicted"] <= e["ate"]["hi"])
        e["control_mean"] = float(yte[d.test.arm == 0].mean())
        if multi:
            picked = np.array(arms)[pred["pick"]]
            base = y[d.train.arm == 0].mean()
            default = max(arms, key=lambda a: y[d.train.arm == a].mean() - base)   # chosen on train only
            pol = M.arm_policy(d.test.arm, picked, yte, arms, default, n_boot=n_boot, seed=D.SEED)
            for f in pol["fixed"]:
                f["name"] = info["arm_names"][info["arms"][f["arm"]]]
            pol["default_name"] = info["arm_names"][info["arms"][default]]
            pol["share"] = {info["arm_names"][info["arms"][a]]: float((picked == a).mean()) for a in arms}
            e["arm_policy"] = pol
        words = {"beats": "Ranking beats random targeting", "worse": "Ranking is worse than random targeting",
                 "unproven": "Ranking is not shown to beat random targeting"}[e["verdict"]]
        return (e, keep), words
    ev, keep = stage("evaluate", _evaluate)

    def _save():
        treated = np.zeros(len(d.test), np.int8)
        treated[np.flatnonzero(keep)] = (d.test.arm[keep] > 0)
        names = [info["arms"][g[0]] if multi or len(g) == 1 else cfg["contrast"] for g in groups]
        sc = pd.DataFrame({"id": d.test.ids, "score": pred["tau"], "p0": pred["p0"], "p1": pred["p1"],
                           "arm": np.array(names)[pred["pick"]], "measurable": keep, "treated": treated, "y": yte})
        conf = {**cfg, "outcome_kind": kind, "arm_labels": names, "features": d.features, "data_hash": d.hash, "seed": D.SEED,
                "n_train": len(d.train), "n_train_total": d.n_train_total, "n_test": len(d.test),
                "params": meta._PARAMS, "timings_ms": dict(timings)}
        c = store.save_run(conf, ev, model, sc)
        return c, f"Saved as version {c['version']}"
    return stage("save", _save)
