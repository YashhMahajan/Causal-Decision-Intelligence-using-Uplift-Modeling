"""GUI engine: loads the preprocessed Hillstrom data and runs a real causal analysis as a
step-by-step job the browser can watch. No modelling logic lives here - it calls src/learners
and src/evaluation, so what the GUI shows is what the library computes."""
from __future__ import annotations

import json
import sys
import threading
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.uplift_metrics import (SEGMENTS, decile_table, incremental_curve,  # noqa: E402
                                           qini_bootstrap, segment_assign, segment_table)
from src.learners.meta import LEARNERS  # noqa: E402

DATA = ROOT / "data" / "processed" / "hillstrom"
SPEC = ROOT / "artifacts" / "hillstrom" / "feature_spec.json"
SAMPLE_POINTS = 2200

STEPS = [
    ("load", "Load customers", "Hillstrom email experiment, cleaned and split"),
    ("check", "Check the experiment was randomized", "Are treated and control customers comparable?"),
    ("fit", "Learn who responds because of the email", None),
    ("score", "Score every held-out customer", "Chance to buy with and without an email"),
    ("segment", "Sort customers into four groups", None),
    ("evaluate", "Test it against reality", "Uses customers the model never saw"),
    ("policy", "Price the targeting decision", "Email fewer people, keep the gain"),
]


class Engine:
    def __init__(self):
        self.lock = threading.Lock()
        self.jobs: dict[str, dict] = {}
        self.models: dict[str, object] = {}
        self._loaded = False

    # ---------------------------------------------------------------- data
    def load(self):
        if self._loaded:
            return
        for f in ("train.parquet", "test.parquet"):
            if not (DATA / f).exists():
                raise FileNotFoundError(
                    f"Missing {DATA / f}. Regenerate with:  pip install -e .  &&  python -m causal_prep.run hillstrom")
        spec = json.loads(SPEC.read_text())
        self.features = spec["X_features"]
        self.train = pd.read_parquet(DATA / "train.parquet")
        self.test = pd.read_parquet(DATA / "test.parquet")
        self._loaded = True

    def meta(self):
        self.load()
        both = pd.concat([self.train, self.test])
        t = both["T"].values
        y = both["conversion"].values
        d = y[t == 1].mean() - y[t == 0].mean()
        se = np.sqrt(y[t == 1].var(ddof=1) / (t == 1).sum() + y[t == 0].var(ddof=1) / (t == 0).sum())
        return {
            "dataset": "Hillstrom email experiment",
            "customers": int(len(both)), "train": int(len(self.train)), "test": int(len(self.test)),
            "treated_share": float(t.mean()), "base_rate": float(y[t == 0].mean()),
            "naive": {"ate": float(d), "lo": float(d - 1.96 * se), "hi": float(d + 1.96 * se)},
            "features": self.features, "steps": [{"id": s[0], "title": s[1], "hint": s[2]} for s in STEPS],
            "learners": [
                {"id": "S", "name": "S-learner", "blurb": "One model sees the email as just another input."},
                {"id": "T", "name": "T-learner", "blurb": "Two models: one for emailed, one for not-emailed."},
                {"id": "X", "name": "X-learner", "blurb": "T-learner refined for the 2:1 emailed-to-control split."},
            ],
        }

    # ---------------------------------------------------------------- jobs
    def start(self, learner: str) -> str:
        if learner not in LEARNERS:
            raise ValueError(f"Unknown learner '{learner}'")
        job_id = uuid.uuid4().hex[:10]
        job = {"id": job_id, "learner": learner, "done": False, "error": None, "result": None,
               "steps": [{"id": s[0], "state": "pending", "ms": None, "detail": None} for s in STEPS]}
        self.jobs[job_id] = job
        threading.Thread(target=self._run, args=(job,), daemon=True).start()
        return job_id

    def _step(self, job, sid, detail=None):
        """Context-free helper: mark running; returns a closure that marks done."""
        st = next(s for s in job["steps"] if s["id"] == sid)
        st["state"] = "running"
        t0 = time.perf_counter()

        def done(detail=None):
            st["ms"] = round((time.perf_counter() - t0) * 1000)
            st["detail"] = detail
            st["state"] = "done"
        return done

    def _run(self, job):
        try:
            job["result"] = self._analyse(job)
        except Exception as e:  # surfaced to the UI, not swallowed
            job["error"] = f"{type(e).__name__}: {e}"
        job["done"] = True

    # ------------------------------------------------------------ analysis
    def _analyse(self, job):
        name = job["learner"]
        done = self._step(job, "load")
        self.load()
        F = self.features
        Xtr, ttr, ytr = self.train[F].values, self.train["T"].values, self.train["conversion"].values
        te = self.test
        Xte, tte, yte, ste = te[F].values, te["T"].values, te["conversion"].values, te["spend"].values
        n = len(te)
        done(f"{len(self.train):,} to learn from, {n:,} held out")

        done = self._step(job, "check")
        Xs = (Xtr - Xtr.mean(0)) / (Xtr.std(0) + 1e-9)
        prop = LogisticRegression(max_iter=300).fit(Xs, ttr)
        auc = roc_auc_score(tte, prop.predict_proba((Xte - Xtr.mean(0)) / (Xtr.std(0) + 1e-9))[:, 1])
        smd = np.abs((Xtr[ttr == 1].mean(0) - Xtr[ttr == 0].mean(0)) /
                     np.sqrt((Xtr[ttr == 1].var(0) + Xtr[ttr == 0].var(0)) / 2 + 1e-12)).max()
        ok = bool(auc < 0.53 and smd < 0.1)
        done(f"Features can't predict who got the email (AUC {auc:.2f}, largest gap {smd:.3f})"
             if ok else f"Warning: groups differ (AUC {auc:.2f}, gap {smd:.3f})")

        done = self._step(job, "fit")
        job["steps"][2]["hint"] = None
        model = LEARNERS[name]().fit(Xtr, ttr, ytr)
        self.models[name] = model
        done(f"{name}-learner trained on {len(Xtr):,} customers")

        done = self._step(job, "score")
        pred = model.predict(Xte)
        tau, p0, p1 = pred["tau"], pred["p0"], pred["p1"]
        done(f"Average effect of an email: {tau.mean() * 100:+.2f} points")

        done = self._step(job, "segment")
        eps = float(tau.mean())                       # Persuadables: lift above the average; Sleeping Dogs: below zero
        seg = segment_assign(tau, p0, eps, 0.0)
        counts = np.bincount(seg, minlength=4)
        done(" · ".join(f"{c / n:.0%} {SEGMENTS[i].lower()}" for i, c in enumerate(counts)))

        done = self._step(job, "evaluate")
        coef, lo, hi, p_pos = qini_bootstrap(tau, tte, yte, n_boot=150)
        deciles = decile_table(tau, tte, yte)
        segs = segment_table(seg, SEGMENTS, tau, tte, yte)
        meta = self.meta()
        verdict = "beats random targeting" if lo > 0 else "can't be told apart from random targeting"
        done(f"Ranking {verdict} (confidence {p_pos:.0%})")

        done = self._step(job, "policy")
        conv = incremental_curve(tau, tte, yte)
        spend = incremental_curve(tau, tte, ste)
        done(f"Best cut-off: email the top {int(np.argmax(conv))}%")

        rng = np.random.default_rng(7)
        idx = np.sort(rng.choice(n, size=min(SAMPLE_POINTS, n), replace=False))
        chan = np.where(te["channel_Web"].values[idx] == 1, "Web",
                        np.where(te["channel_Phone"].values[idx] == 1, "Phone", "Multichannel"))
        zipc = np.where(te["zip_code_Urban"].values[idx] == 1, "Urban",
                        np.where(te["zip_code_Suburban"].values[idx] == 1, "Suburban", "Rural"))
        rnd = lambda a, d=5: np.round(np.asarray(a, dtype=float), d).tolist()  # noqa: E731
        return {
            "learner": name, "n_test": n,
            "naive": meta["naive"], "model_ate": float(tau.mean()),
            "gate_ok": bool(meta["naive"]["lo"] <= tau.mean() <= meta["naive"]["hi"]),
            "randomized": {"ok": ok, "auc": float(auc), "smd": float(smd)},
            "eps": eps, "qini": {"coef": coef, "lo": lo, "hi": hi, "p_positive": p_pos},
            "curves": {"conv": rnd(conv, 3), "spend": rnd(spend, 2)},
            "deciles": deciles, "segments": segs,
            "pts": {
                "tau": rnd(tau[idx]), "p0": rnd(p0[idx]), "p1": rnd(p1[idx]), "seg": seg[idx].tolist(),
                "t": tte[idx].tolist(), "y": yte[idx].tolist(),
                "recency": te["recency"].values[idx].tolist(), "history": rnd(te["history"].values[idx], 2),
                "newbie": te["newbie"].values[idx].tolist(), "mens": te["mens"].values[idx].tolist(),
                "womens": te["womens"].values[idx].tolist(), "channel": chan.tolist(), "zip": zipc.tolist(),
            },
        }

    # ------------------------------------------------------------ what-if
    def whatif(self, learner: str, f: dict):
        model = self.models.get(learner)
        if model is None:
            raise ValueError("Run the analysis first")
        row = {c: 0.0 for c in self.features}
        row["recency"] = float(np.clip(f["recency"], 1, 12))
        hist = float(np.clip(f["history"], 0, 5000))
        row["history"], row["history_log1p"] = hist, float(np.log1p(hist))
        for k in ("mens", "womens", "newbie"):
            row[k] = float(bool(f[k]))
        row["bought_both"] = row["mens"] * row["womens"]
        row[f"zip_code_{f['zip']}"] = 1.0
        row[f"channel_{f['channel']}"] = 1.0
        p = model.predict(np.array([[row[c] for c in self.features]]))
        return {k: float(v[0]) for k, v in p.items()}


ENGINE = Engine()
