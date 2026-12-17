"""Observed lift by segment."""
import numpy as np
import pytest

from src.causal_uplift import data as D
from src.causal_uplift import segments

need_h = pytest.mark.skipif(bool(D.missing_files("hillstrom")), reason="processed Hillstrom data missing")


def test_holm_adjustment():
    assert segments.holm([0.01, 0.04, 0.03]).tolist() == pytest.approx([0.03, 0.06, 0.06])


def test_segment_flags():
    r = np.random.default_rng(0)
    n = 40000
    seg, t = r.integers(0, 3, n), r.integers(0, 2, n)
    seg[:60] = 3
    y = (r.random(n) < 0.2 + 0.1 * t * (seg == 0)).astype(float)
    rows = segments.compare(y, t, {"s": seg}, [("s", i, str(i)) for i in range(4)], True)
    assert rows[0]["flag"] == "effect" and rows[0]["differs"]
    assert rows[1]["flag"] in ("none", "chance") and rows[3]["flag"] == "small"
    assert all(x["p_adj"] >= x["p"] for x in rows)


@need_h
def test_segments_cover_every_customer_and_match_overall():
    e = segments.explore("hillstrom", "visit", "any", "recency")
    assert sum(r["n"] for r in e["rows"]) == 64000 == e["overall"]["n_treated"] + e["overall"]["n_control"]
    x = segments.explore("hillstrom", "visit", "mens_email", "channel", "area")
    assert x["comparisons"] == 9 and sum(r["n_treated"] for r in x["rows"]) == x["overall"]["n_treated"] == 21307
