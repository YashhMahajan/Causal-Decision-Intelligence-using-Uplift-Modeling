"""S-, T- and X-learners with gradient-boosted base models.

Common interface:  fit(X, t, y)  then  predict(X) -> dict(p0=, p1=, tau=)
  p0 = predicted outcome without treatment, p1 = with treatment, tau = p1 - p0 (the CATE).
Base models are deliberately shallow and regularised: Hillstrom conversion is ~0.9%, so
deep trees fit noise and the learned effect is dominated by variance.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier as HGBC
from sklearn.ensemble import HistGradientBoostingRegressor as HGBR

_PARAMS = dict(max_depth=3, learning_rate=0.05, max_iter=120, min_samples_leaf=100,
               l2_regularization=1.0, random_state=0)


def _clf():
    return HGBC(**_PARAMS)


def _reg():
    return HGBR(**_PARAMS)


def _p1(model, X):
    return model.predict_proba(X)[:, 1]


class SLearner:
    """One model on [X, t]; effect = f(X, 1) - f(X, 0)."""
    name = "S"

    def fit(self, X, t, y):
        self.m_ = _clf().fit(np.column_stack([X, t]), y)
        return self

    def predict(self, X):
        X = np.asarray(X)
        p0 = _p1(self.m_, np.column_stack([X, np.zeros(len(X))]))
        p1 = _p1(self.m_, np.column_stack([X, np.ones(len(X))]))
        return {"p0": p0, "p1": p1, "tau": p1 - p0}


class TLearner:
    """Separate outcome models for treated and control; effect = mu1 - mu0."""
    name = "T"

    def fit(self, X, t, y):
        X, t, y = np.asarray(X), np.asarray(t), np.asarray(y)
        self.m0_ = _clf().fit(X[t == 0], y[t == 0])
        self.m1_ = _clf().fit(X[t == 1], y[t == 1])
        return self

    def predict(self, X):
        p0, p1 = _p1(self.m0_, X), _p1(self.m1_, X)
        return {"p0": p0, "p1": p1, "tau": p1 - p0}


class XLearner(TLearner):
    """T-learner outcome models, then regress the imputed individual effects and blend the two
    effect models with the propensity (constant e = share treated, valid for a randomized trial)."""
    name = "X"

    def fit(self, X, t, y):
        super().fit(X, t, y)
        X, t, y = np.asarray(X), np.asarray(t), np.asarray(y)
        d1 = y[t == 1] - _p1(self.m0_, X[t == 1])      # treated: observed - predicted control outcome
        d0 = _p1(self.m1_, X[t == 0]) - y[t == 0]      # control: predicted treated outcome - observed
        self.tau1_ = _reg().fit(X[t == 1], d1)
        self.tau0_ = _reg().fit(X[t == 0], d0)
        self.e_ = float(t.mean())
        return self

    def predict(self, X):
        p0 = _p1(self.m0_, X)
        tau = self.e_ * self.tau0_.predict(X) + (1 - self.e_) * self.tau1_.predict(X)
        return {"p0": p0, "p1": p0 + tau, "tau": tau}


LEARNERS = {"S": SLearner, "T": TLearner, "X": XLearner}
