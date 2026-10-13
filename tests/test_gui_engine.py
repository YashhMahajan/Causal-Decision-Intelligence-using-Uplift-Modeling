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
