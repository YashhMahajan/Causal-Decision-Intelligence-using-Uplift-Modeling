import numpy as np

from src.evaluation.uplift_metrics import (decile_table, incremental_curve, qini_bootstrap,
                                           qini_coefficient, segment_assign)
from src.learners.meta import LEARNERS


def _synthetic(n=30000, seed=1):
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, 3))
    t = (r.random(n) < 0.5).astype(int)
    tau = 0.25 * (X[:, 0] > 0) - 0.15 * (X[:, 0] < -1)         # persuadables and sleeping dogs
    p0 = 0.2 + 0.1 * (X[:, 1] > 0)
    y = (r.random(n) < np.clip(p0 + t * tau, 0, 1)).astype(int)
    return X, t, y, tau


def test_learners_recover_effect_direction():
    X, t, y, tau = _synthetic()
    for name, cls in LEARNERS.items():
        pred = cls().fit(X[:20000], t[:20000], y[:20000]).predict(X[20000:])
        assert np.corrcoef(pred["tau"], tau[20000:])[0, 1] > 0.6, name
        assert np.allclose(pred["p1"] - pred["p0"], pred["tau"], atol=1e-9)


def test_qini_beats_random_for_good_scores_not_for_noise():
    X, t, y, tau = _synthetic()
    good = qini_bootstrap(tau, t, y, n_boot=30)
    noise = qini_bootstrap(np.random.default_rng(0).normal(size=len(t)), t, y, n_boot=30)
    assert good[1] > 0 and good[3] > 0.95
    assert abs(noise[0]) < 0.2 * good[0]          # random scores carry ~no ranking signal


def test_curve_endpoint_equals_naive_effect_total():
    X, t, y, tau = _synthetic()
    c = incremental_curve(tau, t, y)
    naive = (y[t == 1].mean() - y[t == 0].mean()) * len(y)
    assert abs(c[-1] - naive) < 1e-6 and c[0] == 0


def test_deciles_monotone_for_oracle_scores():
    X, t, y, tau = _synthetic()
    obs = [r["obs"] for r in decile_table(tau + 1e-6 * np.random.default_rng(0).normal(size=len(t)), t, y)]
    assert obs[0] > obs[-1]


def test_segments_cover_everyone():
    seg = segment_assign(np.array([0.1, -0.1, 0.01, 0.01]), np.array([0.1, 0.1, 0.9, 0.0]), 0.05)
    assert seg.tolist() == [0, 3, 1, 2]


def test_prefix_sums_match_incremental_curve_cut_points():
    from src.evaluation.uplift_metrics import prefix_sums
    score = np.array([0.1, 0.9, 0.5, 0.7])
    idx, cs = prefix_sums(score, np.column_stack([np.ones(4), [1, 2, 3, 4]]), points=5)
    assert idx.tolist() == [0, 1, 2, 3, 4]
    assert cs[:, 0].tolist() == [0, 1, 2, 3, 4]
    assert cs[:, 1].tolist() == [0, 2, 6, 9, 10]          # order by score: 0.9 (2), 0.7 (4), 0.5 (3), 0.1 (1)
