"""HTTP routes for the decision screens, mounted under /api/dp/ by gui/server.py.

Long work runs on one background thread and is polled, so the page stays responsive and two
trainings never compete for memory. All logic lives in src/causal_uplift."""
from __future__ import annotations

import json
import logging
import logging.handlers
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import parse_qsl, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.causal_uplift import (data, experiment, models, optimizer, report, scoring,  # noqa: E402
                               segments, store, training)
from src.config import ASSUMED_COST_PER_CONTACT  # noqa: E402

PREFIX = "/api/dp/"
log = logging.getLogger("uplift.decisions")
BALANCE_STAGES = [("load", "Load the training customers"), ("smd", "Compare the groups on every feature"),
                  ("propensity", "Try to predict who was contacted")]


def setup_logging():
    if log.handlers:
        return
    store.HOME.mkdir(parents=True, exist_ok=True)
    h = logging.handlers.RotatingFileHandler(store.HOME / "app.log", maxBytes=1_000_000, backupCount=2, encoding="utf-8")
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(h)
    log.setLevel(logging.INFO)
    log.propagate = False


# ------------------------------------------------------------------ background jobs
class Job(training.Progress):
    def __init__(self, kind, stages, config):
        self.id, self.kind, self.config = uuid.uuid4().hex[:12], kind, config
        self.state, self.error, self.result, self.cancelled = "queued", None, None, False
        self.stages = [{"id": i, "title": t, "state": "pending", "ms": None, "detail": None, "t0": None} for i, t in stages]

    def _get(self, sid):
        return next(s for s in self.stages if s["id"] == sid)

    def start(self, sid):
        if self.cancelled:
            raise training.Cancelled()
        self._get(sid).update(state="running", t0=time.perf_counter())

    def note(self, sid, detail):
        if self.cancelled:
            raise training.Cancelled()
        self._get(sid)["detail"] = detail

    def done(self, sid, ms, detail):
        s = self._get(sid)
        s.update(state="done", detail=detail, ms=ms if ms is not None else round((time.perf_counter() - s["t0"]) * 1000))

    def view(self):
        now = time.perf_counter()
        st = [{k: s[k] for k in ("id", "title", "state", "detail")} |
              {"ms": round((now - s["t0"]) * 1000) if s["state"] == "running" else s["ms"]} for s in list(self.stages)]
        return {"id": self.id, "kind": self.kind, "state": self.state, "error": self.error, "result": self.result,
                "config": self.config, "stages": st, "cancelling": self.cancelled and self.state == "running"}


class Jobs:
    def __init__(self):
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="uplift-job")
        self.lock = threading.Lock()
        self.jobs: dict[str, Job] = {}

    def submit(self, kind, stages, config, fn) -> dict:
        job = Job(kind, stages, config)
        with self.lock:
            if sum(j.state in ("queued", "running") for j in self.jobs.values()) >= 8:
                raise data.InputError("Eight jobs are already waiting. Let some finish first.")
            self.jobs[job.id] = job
            for old in [j for j in self.jobs.values() if j.state not in ("queued", "running")][:-30]:
                del self.jobs[old.id]
        self.pool.submit(self._run, job, fn)
        return job.view()

    def _run(self, job, fn):
        try:
            if job.cancelled:
                raise training.Cancelled()
            job.state = "running"
            log.info("job %s started %s %s", job.id, job.kind, job.config)
            job.result = store.jsonable(fn(job))
            job.state = "done"
            log.info("job %s done", job.id)
        except training.Cancelled:
            job.state = "cancelled"
            log.info("job %s cancelled", job.id)
        except data.InputError as e:
            job.error, job.state = str(e), "error"
        except MemoryError:
            job.error, job.state = "The computer ran out of memory. Close other apps, or use quick mode.", "error"
            log.exception("job %s", job.id)
        except Exception as e:
            job.error, job.state = f"{type(e).__name__}: {e}. Details are in uplift_runs/app.log.", "error"
            log.exception("job %s failed", job.id)

    def get(self, i) -> Job:
        if i not in self.jobs:
            raise data.InputError("That job is gone. The app may have been restarted.")
        return self.jobs[i]


JOBS = Jobs()


# ------------------------------------------------------------------ routes
def catalog(q, b):
    out = []
    active = store.active_map()
    for ds, i in data.DATASETS.items():
        miss = data.missing_files(ds)
        out.append({"id": ds, **{k: i[k] for k in ("title", "about", "contact", "currency", "primary", "quick")},
                    "outcomes": [{"id": k, **v} for k, v in i["outcomes"].items()],
                    "contrasts": [{"id": k, "label": v["label"], "multi": bool(v.get("multi"))} for k, v in i["contrasts"].items()],
                    "ready": not miss, "missing": miss, "commands": i["commands"], "active": active.get(ds), "default_cost": ASSUMED_COST_PER_CONTACT})
    return {"datasets": out, "learners": [{"id": k, "blurb": v} for k, v in models.LEARNERS.items()],
            "jobs": [j.view() for j in list(JOBS.jobs.values()) if j.kind == "train" and j.state in ("queued", "running")]}


def train(q, b):
    cfg = training.check_config(b)
    return JOBS.submit("train", training.STAGES, cfg, lambda job: training.train(cfg, job))


def start_balance(q, b):
    ds, c = b.get("dataset"), b.get("contrast") or "any"
    data.contrast(ds, c)
    data.require(ds)
    return JOBS.submit("balance", BALANCE_STAGES, {"dataset": ds, "contrast": c}, lambda job: experiment.balance(ds, c, job))


def cancel(q, b):
    j = JOBS.get(b.get("id"))
    j.cancelled = True
    return j.view()


def list_runs(q, b):
    ds = q.get("dataset")
    if ds:
        data.dataset(ds)
    act = store.active_map()
    rows = []
    for c in store.runs(ds):
        m = store.run(c["id"])["metrics"]
        rows.append({k: c[k] for k in ("id", "version", "created", "dataset", "outcome", "outcome_kind", "contrast", "learner", "mode", "n_train", "data_hash")}
                    | {"active": act.get(c["dataset"]) == c["id"], "verdict": m["verdict"], "flat": m["flat"], "qini": m["qini"], "auuc": m["auuc"],
                       "val_qini": m["validation"]["qini"], "top20": next(u for u in m["uplift_at"] if u["k"] == 20)})
    return {"runs": rows}


def activate(q, b):
    log.info("activate %s", b.get("id"))
    return {"active": store.activate(b.get("id"))}


def example(q, b):
    try:
        seed = int(q.get("seed", 0))
    except ValueError:
        raise data.InputError("seed must be a whole number") from None
    return scoring.example(q.get("dataset"), seed)


def defaults(q, b):
    """Starting value per result. Only Hillstrom records money, so only it gets a suggestion."""
    run = store.active_run(q.get("dataset"))
    c = run["config"]
    out = {"run": c, "verdict": run["metrics"]["verdict"], "warnings": run["warnings"], "audience": c["n_test"], "value": None, "value_note": None,
           "scores": [s for s in store.score_sets() if s["dataset"] == c["dataset"] and s["run"] == c["id"]][:20]}
    if c["dataset"] == "hillstrom":
        if c["outcome"] == "conversion":
            tr = data.load("hillstrom").train.y
            aov = float(tr["spend"][tr["conversion"] == 1].mean())
            out.update(value=round(aov * 0.4, 2), value_note=f"Starts at 40% margin on the ${aov:,.0f} average order in the training data.")
        elif c["outcome"] == "spend":
            out.update(value=0.4, value_note="Starts at 40% margin: each extra $1 of spend earns $0.40.")
    return out


def history(q, b):
    return {"runs": list_runs({}, None)["runs"], "scores": store.score_sets(), "decisions": [
        {k: d[k] for k in ("id", "created", "dataset", "run", "version", "outcome_label", "outcome_kind", "audience", "inputs")}
        | {"n": d["result"]["n"], "measured": d["result"]["measured"] and {k: d["result"]["measured"][k] for k in ("profit", "profit_ci")},
           "verdict": d["result"].get("verdict")} for d in store.decisions()]}


GET = {
    "catalog": catalog,
    "job": lambda q, b: JOBS.get(q.get("id")).view(),
    "runs": list_runs,
    "run": lambda q, b: store.run(q.get("id")),
    "schema": lambda q, b: scoring.schema(q.get("dataset")),
    "example": example,
    "defaults": defaults,
    "segments": lambda q, b: segments.explore(q.get("dataset"), q.get("outcome"), q.get("contrast"), q.get("dim") or "all", q.get("cross") or ""),
    "armcounts": lambda q, b: experiment.arm_counts(q.get("dataset")),
    "history": history,
}
POST = {
    "train": train, "cancel": cancel, "activate": activate, "balance": start_balance,
    "whatif": lambda q, b: scoring.what_if(b.get("dataset"), b.get("values") or {}),
    "optimize": lambda q, b: optimizer.plan(b),
    "samplesize": lambda q, b: experiment.plan_test(b),
    "srm": lambda q, b: experiment.srm(b),
}
FILES = {
    "template.csv": lambda q: (scoring.template(q.get("dataset")).encode("utf-8"), "text/csv", f"{q.get('dataset')}_template.csv"),
    "scores.csv": lambda q: (store.scores_file(q.get("id")).read_bytes(), "text/csv", f"scores_{q.get('id')}.csv"),
    "targets.csv": lambda q: (store.targets_file(q.get("id")).read_bytes(), "text/csv", f"contact_list_{q.get('id')}.csv"),
    "report.html": lambda q: (report.html(q.get("id")).encode("utf-8"), "text/html", f"decision_report_{q.get('id')}.html"),
}


def _send(h, status, body, ctype, name=None):
    h.send_response(status)
    h.send_header("Content-Type", ctype + "; charset=utf-8")
    h.send_header("Content-Length", str(len(body)))
    h.send_header("Cache-Control", "no-store")
    h.send_header("X-Content-Type-Options", "nosniff")
    if name:
        h.send_header("Content-Disposition", f'attachment; filename="{name}"')
    h.end_headers()
    h.wfile.write(body)


def _json(h, obj, status=200):
    _send(h, status, json.dumps(store.jsonable(obj), allow_nan=False).encode(), "application/json")


def handle(h, method, url):
    route, q = url.path[len(PREFIX):], dict(parse_qsl(url.query))
    try:
        setup_logging()
        if method == "GET":
            if route in FILES:
                return _send(h, 200, *FILES[route](q))
            if route in GET:
                return _json(h, GET[route](q, None))
            return _json(h, {"error": "Not found"}, 404)
        # Another website open in the same browser must not be able to start work here.
        origin = h.headers.get("Origin")
        if origin and urlparse(origin).netloc != h.headers.get("Host"):
            h.close_connection = True
            return _json(h, {"error": "Request from another site refused"}, 403)
        try:
            n = int(h.headers.get("Content-Length", 0))
        except ValueError:
            n = -1
        if n < 0 or n > scoring.MAX_BYTES:
            h.close_connection = True
            return _json(h, {"error": f"The file is larger than {scoring.MAX_BYTES // 1024 // 1024} MB. Split it and upload the parts."}, 413)
        raw = h.rfile.read(n)
        if route == "score":
            return _json(h, scoring.score_file(q.get("dataset"), raw, q.get("name") or "upload.csv"))
        if route not in POST:
            return _json(h, {"error": "Not found"}, 404)
        try:
            body = json.loads(raw or b"{}")
        except ValueError:
            raise data.InputError("The request is not valid JSON") from None
        if not isinstance(body, dict):
            raise data.InputError("The request must be a JSON object")
        return _json(h, POST[route](q, body))
    except data.MissingData as e:
        _json(h, {"error": str(e), "commands": e.commands}, 409)
    except data.InputError as e:
        _json(h, {"error": str(e)}, 400)
    except (BrokenPipeError, ConnectionResetError):
        pass
    except Exception as e:
        log.exception("%s %s failed", method, route)
        _json(h, {"error": f"{type(e).__name__}: {e}. Details are in uplift_runs/app.log."}, 500)
