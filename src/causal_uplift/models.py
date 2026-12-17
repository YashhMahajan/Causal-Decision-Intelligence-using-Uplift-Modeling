"""Uplift models for one or several treatment arms, built from the learners in src/learners/meta.py.

Binary outcomes use those learners unchanged. Amounts (spend) use the same S/T/X recipes with
regression base models. With several arms, each arm gets its own learner against the shared control
group, and the recommended arm is the one with the highest predicted effect."""
from __future__ import annotations

import numpy as np

from src.learners import meta


class _SAmount:
    def fit(self, X, t, y):
        self.m_ = meta._reg().fit(np.column_stack([X, t]), y)
        return self

    def predict(self, X):
        p0 = self.m_.predict(np.column_stack([X, np.zeros(len(X))]))
        p1 = self.m_.predict(np.column_stack([X, np.ones(len(X))]))
        return {"p0": p0, "p1": p1, "tau": p1 - p0}


class _TAmount:
    def fit(self, X, t, y):
        self.m0_ = meta._reg().fit(X[t == 0], y[t == 0])
        self.m1_ = meta._reg().fit(X[t == 1], y[t == 1])
        return self

    def predict(self, X):
        p0, p1 = self.m0_.predict(X), self.m1_.predict(X)
        return {"p0": p0, "p1": p1, "tau": p1 - p0}


class _XAmount(_TAmount):
    def fit(self, X, t, y):
        super().fit(X, t, y)
        self.tau1_ = meta._reg().fit(X[t == 1], y[t == 1] - self.m0_.predict(X[t == 1]))
        self.tau0_ = meta._reg().fit(X[t == 0], self.m1_.predict(X[t == 0]) - y[t == 0])
        self.e_ = float(t.mean())
        return self

    def predict(self, X):
        p0 = self.m0_.predict(X)
        tau = self.e_ * self.tau0_.predict(X) + (1 - self.e_) * self.tau1_.predict(X)
        return {"p0": p0, "p1": p0 + tau, "tau": tau}


AMOUNT = {"S": _SAmount, "T": _TAmount, "X": _XAmount}
LEARNERS = {
    "S": "One model sees the contact as just another input.",
    "T": "Two models: one for contacted customers, one for the rest.",
    "X": "T-learner refined for uneven group sizes.",
}


class UpliftModel:
    def __init__(self, learner: str, kind: str, arm_groups: list[list[int]]):
        """arm_groups: one entry per learner; each lists the arm codes counted as treated.
        [[1, 2]] pools two arms into one effect; [[1], [2]] gives each arm its own effect."""
        self.learner, self.kind, self.arm_groups = learner, kind, arm_groups
        self.models_ = []

    def fit(self, X, arm, y, on_fit=None):
        self.models_ = []
        for g in self.arm_groups:
            m = (arm == 0) | np.isin(arm, g)
            t = (arm[m] > 0).astype(int)
            if t.sum() < 50 or (t == 0).sum() < 50:
                raise ValueError("Too few customers in one of the groups to fit a model")
            cls = meta.LEARNERS[self.learner] if self.kind == "binary" else AMOUNT[self.learner]
            yy = y[m].astype(int) if self.kind == "binary" else y[m]
            self.models_.append(cls().fit(X[m], t, yy))
            if on_fit:
                on_fit(len(self.models_))
        return self

    def predict(self, X) -> dict:
        ps = [m.predict(X) for m in self.models_]
        tau = np.column_stack([p["tau"] for p in ps])
        p0 = np.column_stack([p["p0"] for p in ps])
        pick = tau.argmax(1)
        r = np.arange(len(tau))
        return {"tau": tau[r, pick], "p0": p0[r, pick], "p1": p0[r, pick] + tau[r, pick],
                "pick": pick, "tau_all": tau}
