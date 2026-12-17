"""The HTTP routes behind the Decide screens."""
import json
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from src.causal_uplift import data as D

need_h = pytest.mark.skipif(bool(D.missing_files("hillstrom")), reason="processed Hillstrom data missing")


@pytest.fixture(scope="module")
def site(home):
    from gui.server import Handler
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def call(site, path, body=None, headers=None):
    raw = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(site + "/api/dp/" + path, raw, headers or {})) as r:
            b = r.read()
            return r.status, json.loads(b) if "json" in r.headers["Content-Type"] else b
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


@need_h
def test_api_flow(site):
    s, j = call(site, "train", {"dataset": "hillstrom", "outcome": "visit", "contrast": "best", "learner": "T"})
    assert s == 200
    t0 = time.time()
    while j["state"] in ("queued", "running") and time.time() - t0 < 60:
        time.sleep(0.05)
        j = call(site, f"job?id={j['id']}")[1]
    assert j["state"] == "done" and all(x["state"] == "done" for x in j["stages"])
    rid = j["result"]["id"]
    assert call(site, "activate", {"id": rid})[1]["active"]["hillstrom"] == rid
    p = call(site, "optimize", {"dataset": "hillstrom", "cost": 0.1, "value": 1, "budget": 100})[1]["decision"]
    assert {t["contact"] for t in call(site, "optimize", {"dataset": "hillstrom", "cost": 0.1, "value": 1, "budget": 100})[1]["top"]} <= {"Men's email", "Women's email"}
    assert call(site, f"targets.csv?id={p['id']}")[1].startswith(b"rank,customer_id")
    assert b"Contact 1,000" in call(site, f"report.html?id={p['id']}")[1]
    h = call(site, "history")[1]
    assert any(d["id"] == p["id"] for d in h["decisions"]) and any(r["id"] == rid for r in h["runs"])


def test_api_errors_are_clean(site):
    assert call(site, "train", {"dataset": "nope"})[0] == 400
    assert call(site, "nothing")[0] == 404
    assert call(site, "srm", b"{broken")[0] == 400
    assert call(site, "srm", b"[1]")[0] == 400
    assert call(site, "report.html?id=../../x")[0] == 400
    assert call(site, "srm", {"counts": [10, 10], "ratio": [1, 1]}, {"Origin": "http://evil.example"})[0] == 403
