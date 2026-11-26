import json
import time

import pytest

from gui.engine import DATA, ENGINE
from gui.server import _clean

pytestmark = pytest.mark.skipif(not (DATA / "test.parquet").exists(), reason="processed Hillstrom data missing")


def _run(learner):
    job = ENGINE.jobs[ENGINE.start(learner)]
    t0 = time.time()
    while not job["done"] and time.time() - t0 < 60:
        time.sleep(0.05)
    assert job["error"] is None, job["error"]
    return job


def test_every_learner_completes_and_matches_experiment():
    for name in "STX":
        job = _run(name)
        r = job["result"]
        assert all(s["state"] == "done" for s in job["steps"])
        assert r["gate_ok"], f"{name}-learner average effect disagrees with the randomized experiment"
        assert len(r["pts"]["tau"]) == 2200 and r["curves"]["conv"][0] == 0
        json.dumps(_clean(r), allow_nan=False)         # must be valid JSON for the browser (no NaN)


def test_whatif_changes_with_inputs_and_requires_a_run():
    _run("T")
    base = dict(recency=3, history=300, newbie=1, mens=1, womens=0, zip="Urban", channel="Web")
    a = ENGINE.whatif("T", base)
    b = ENGINE.whatif("T", {**base, "recency": 11, "channel": "Phone"})
    assert a["tau"] != b["tau"] and abs(a["p1"] - a["p0"] - a["tau"]) < 1e-9
    with pytest.raises(ValueError):
        ENGINE.whatif("nope", base)


def test_business_metrics_cover_every_plan_and_agree_at_full_send():
    r = _run("T")["result"]
    b = r["biz"]
    assert set(b["cum"]) == {"uplift", "response", "rfm"}
    full = {k: c["tau"][100] for k, c in b["cum"].items()}
    # Emailing everyone is the same plan whatever the ranking, so the totals must agree.
    assert max(full.values()) - min(full.values()) < 1e-6
    for c in b["cum"].values():
        assert c["n"][0] == 0 and c["n"][100] == r["n_test"]
        assert sum(seg[100] for seg in c["seg"]) == r["n_test"]
        assert c["mconv"][100] == pytest.approx(r["curves"]["conv"][100], abs=1e-3)   # measured, everyone emailed
    # The causal plan emails Persuadables first, so at any cut-off it reaches at least as many as the other plans.
    for k in (20, 40, 60):
        assert b["cum"]["uplift"]["seg"][0][k] >= max(b["cum"]["response"]["seg"][0][k], b["cum"]["rfm"]["seg"][0][k])
    assert b["aov"] > 0 and 0 < b["visit_base"] < 1 and b["p0_sum"] > 0
    assert len(r["pts"]["rfm"]) == len(r["pts"]["tau"]) == len(r["pts"]["tauv"])
