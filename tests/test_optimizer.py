"""Contact-list math and the decision report built from it."""
import numpy as np
import pandas as pd
import pytest

from src.causal_uplift import data as D
from src.causal_uplift import optimizer as O
from src.causal_uplift import report, scoring, store

need_h = pytest.mark.skipif(bool(D.missing_files("hillstrom")), reason="processed Hillstrom data missing")


def _rct(n=20000, seed=0):
    r = np.random.default_rng(seed)
    x, t = r.normal(size=n), r.integers(0, 2, n)
    tau = np.where(x > 0, 0.2, -0.05)
    return x, t, (r.random(n) < 0.3 + t * tau).astype(float), tau


def test_choose_respects_profit_and_budget():
    s = np.array([0.10, 0.01, 0.05, -0.02, 0.03])
    pick, why = O.choose(s, cost=1, value=50, budget=100)        # worth it when lift > 0.02
    assert pick.tolist() == [0, 2, 4] and why == "profit"
    pick, why = O.choose(s, cost=1, value=50, budget=2.99)
    assert pick.tolist() == [0, 2] and why == "budget"
    assert len(O.choose(np.full(10, 0.1), 0.1, 50, 0.3)[0]) == 3  # 0.3 / 0.1 must not round down to 2
    assert len(O.choose(s, 1, 50, 0)[0]) == 0
    assert O.choose(s, 0, 50, 0)[0].tolist() == [0, 2, 4, 1]      # free contacts: everyone with positive lift


def test_choice_is_the_best_possible_subset():
    from itertools import combinations
    s = np.random.default_rng(3).normal(0.02, 0.03, 9)
    best = max(sum(40 * s[i] - 1 for i in c) for k in range(5) for c in combinations(range(9), k))
    assert (40 * s[O.choose(s, 1, 40, 4)[0]] - 1).sum() == pytest.approx(best)


def test_measure_matches_direct_difference():
    x, t, y, tau = _rct()
    sel = x > 0
    m = O.measure(sel, t, y, 200)
    d = y[sel & (t == 1)].mean() - y[sel & (t == 0)].mean()
    assert m["lift"] == pytest.approx(d) and m["lift_ci"][0] < 0.2 < m["lift_ci"][1]
    assert m["gain"] == pytest.approx(d - (y[t == 1].mean() - y[t == 0].mean())) and m["gain_ci"][0] > 0
    assert O.measure(np.arange(len(x)) < 10, t, y) is None


@need_h
def test_plan_money_adds_up_and_report_uses_it(run):
    store.activate(run["id"])
    p = O.plan({"dataset": "hillstrom", "cost": 0.5, "value": 10, "budget": 1000})["decision"]
    r, m = p["result"], p["result"]["measured"]
    assert r["n"] == 2000 and r["spend"] == 1000 and r["limit"] == "budget"
    assert m["profit"] == pytest.approx(2000 * (10 * m["lift"] - 0.5))
    assert m["gain_profit"] == pytest.approx(m["profit"] - m["random_profit"])
    assert m["profit_ci"][0] < m["profit"] < m["profit_ci"][1]
    t = pd.read_csv(store.targets_file(p["id"]))
    assert len(t) == 2000 and t["customer_id"].is_unique and t["estimated_lift"].is_monotonic_decreasing
    assert t["expected_profit"].sum() == pytest.approx(r["estimate"]["profit"])
    h = report.html(p["id"])
    assert "Contact 2,000 of 12,800" in h and p["run"] in h and "<script" not in h
    none = O.plan({"dataset": "hillstrom", "cost": 100, "value": 1, "budget": 1000})["decision"]
    assert none["result"]["n"] == 0 and "Contact nobody" in report.html(none["id"])


@need_h
def test_uploaded_audience_can_be_planned_and_names_are_escaped(run):
    store.activate(run["id"])
    raw = scoring._raw_frame("hillstrom").head(400).to_csv(index=False).encode()
    sid = scoring.score_file("hillstrom", raw, "<script>x</script>.csv")["meta"]["id"]
    p = O.plan({"dataset": "hillstrom", "cost": 0.1, "value": 10, "budget": 20, "audience": sid})["decision"]
    assert p["result"]["n"] == 200 and p["result"]["measured"] and "lo" not in p["result"]["curve"]
    assert "<script" not in report.html(p["id"])


@pytest.mark.parametrize("bad", [{"cost": -1}, {"value": 0}, {"budget": "lots"}, {"budget": float("nan")}])
def test_plan_rejects_bad_money(bad):
    with pytest.raises(D.InputError):
        O.plan({"dataset": "hillstrom", "cost": 1, "value": 1, "budget": 1, **bad})
