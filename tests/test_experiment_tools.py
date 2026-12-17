"""Sample size, power, sample ratio and balance."""
import numpy as np
import pytest

from src.causal_uplift import data as D
from src.causal_uplift import experiment as E

need_h = pytest.mark.skipif(bool(D.missing_files("hillstrom")), reason="processed Hillstrom data missing")


def test_sample_size_textbook_value_and_round_trip():
    s = E.sample_size(0.10, 0.02, 0.5)
    assert s["treated"] == s["control"] == 3841                      # 10% vs 12%, 5% two-sided, 80% power
    assert E.power(0.10, 0.02, 0.5, s["total"]) == pytest.approx(0.8, abs=1e-3)
    assert E.detectable(0.10, 0.5, s["total"]) == pytest.approx(0.02, abs=1e-4)
    u = E.sample_size(0.10, 0.02, 0.75)
    assert u["total"] > s["total"] and u["treated"] == pytest.approx(3 * u["control"], abs=3)


def test_power_matches_simulation():
    r = np.random.default_rng(0)
    a, b = r.binomial(2000, 0.13, 4000) / 2000, r.binomial(2000, 0.10, 4000) / 2000
    pool = (a + b) / 2
    z = (a - b) / np.sqrt(2 * pool * (1 - pool) / 2000)
    assert E.power(0.10, 0.03, 0.5, 4000) == pytest.approx((np.abs(z) > 1.96).mean(), abs=0.025)


def test_sample_ratio_check():
    assert not E.srm({"counts": [21306, 21307, 21387], "ratio": [1, 1, 1]})["mismatch"]
    r = E.srm({"counts": [5000, 5400], "ratio": [1, 1]})
    assert r["mismatch"] and r["chi2"] == pytest.approx(15.3846, abs=1e-3)
    for bad in ({"counts": [1], "ratio": [1]}, {"counts": [10.5, 10], "ratio": [1, 1]}, {"counts": [10, 10], "ratio": [1, 0]}, {}):
        with pytest.raises(D.InputError):
            E.srm(bad)


@need_h
def test_balance_of_the_real_experiment():
    b = E.balance("hillstrom", "mens_email")
    assert b["ok"] and b["n_flagged"] == 0 and sum(b["hist_treated"]) == pytest.approx(1)
