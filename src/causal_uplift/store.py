"""Everything the app writes: model runs, the active model per dataset, scored files, decisions.

  uplift_runs/models/<dataset>/<run>/   model.joblib  config.json  metrics.json  test_scores.parquet
  uplift_runs/scores/<id>/              meta.json  scores.csv
  uplift_runs/decisions/<id>/           decision.json  targets.csv
  uplift_runs/active.json               {dataset: run}

Folders are written under a temporary name and renamed, so a crash never leaves half a run listed."""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import secrets
import threading
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from . import data as D

HOME = D.ROOT / "uplift_runs"
_ID = re.compile(r"^[0-9]{8}-[0-9]{6}-[a-z0-9-]{1,24}$")
_lock = threading.RLock()
_models: dict[str, object] = {}


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, np.generic):
        return jsonable(o.item())
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def new_id(tag: str) -> str:
    return f"{dt.datetime.now():%Y%m%d-%H%M%S}-{tag.lower()}-{secrets.token_hex(2)}"


def check_id(i: str) -> str:
    if not isinstance(i, str) or not _ID.match(i):
        raise D.InputError("Unknown id")
    return i


def _write_json(p: Path, obj):
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(jsonable(obj), indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, p)


def _read(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def _folder(kind: str, i: str, fill) -> Path:
    final = HOME / kind / i
    tmp = final.with_name(".tmp-" + i)
    tmp.mkdir(parents=True)
    fill(tmp)
    os.replace(tmp, final)
    return final


# ------------------------------------------------------------------ model runs
def _run_dir(run_id: str) -> Path:
    check_id(run_id)
    for ds in D.DATASETS:
        p = HOME / "models" / ds / run_id
        if (p / "config.json").exists():
            return p
    raise D.InputError("That model run does not exist")


def save_run(config: dict, metrics: dict, model, scores: pd.DataFrame) -> dict:
    with _lock:
        ds = config["dataset"]
        version = 1 + max([r["version"] for r in runs(ds)], default=0)
        config = {**config, "id": new_id(config["learner"]), "version": version, "created": now(),
                  "sklearn": sklearn.__version__, "numpy": np.__version__}

        def fill(p):
            joblib.dump(model, p / "model.joblib", compress=3)
            scores.to_parquet(p / "test_scores.parquet", index=False)
            _write_json(p / "metrics.json", metrics)
            _write_json(p / "config.json", config)
        _folder(f"models/{ds}", config["id"], fill)
        if ds not in active_map():
            activate(config["id"])
        return config


def runs(ds: str | None = None) -> list[dict]:
    out = []
    for d in ([ds] if ds else D.DATASETS):
        base = HOME / "models" / d
        for p in (base.iterdir() if base.exists() else []):
            if p.name.startswith(".") or not (p / "config.json").exists():
                continue
            out.append(_read(p / "config.json"))
    return sorted(out, key=lambda r: (r["created"], r["version"]), reverse=True)


def run(run_id: str) -> dict:
    p = _run_dir(run_id)
    c = _read(p / "config.json")
    return {"config": c, "metrics": _read(p / "metrics.json"), "warnings": run_warnings(c)}


def run_warnings(c: dict) -> list[str]:
    w = []
    try:
        if D.data_hash(c["dataset"]) != c["data_hash"]:
            w.append("The prepared data changed after this model was trained. Retrain before relying on it.")
    except D.InputError:
        w.append("The prepared data for this model is no longer on this computer.")
    if c["sklearn"] != sklearn.__version__:
        w.append(f"Trained with scikit-learn {c['sklearn']}, now running {sklearn.__version__}. Retrain if scoring fails.")
    return w


def model(run_id: str):
    p = _run_dir(run_id)
    with _lock:
        if run_id not in _models:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    _models[run_id] = joblib.load(p / "model.joblib")
            except Exception as e:
                raise D.InputError(f"This model file can't be opened with the installed packages ({type(e).__name__}). "
                                   "Train it again in Model Lab.") from e
            while len(_models) > 6:
                _models.pop(next(iter(_models)))
        return _models[run_id]


def test_scores(run_id: str) -> pd.DataFrame:
    return pd.read_parquet(_run_dir(run_id) / "test_scores.parquet")


def active_map() -> dict:
    p = HOME / "active.json"
    return _read(p) if p.exists() else {}


def activate(run_id: str) -> dict:
    with _lock:
        ds = _read(_run_dir(run_id) / "config.json")["dataset"]
        m = {**active_map(), ds: run_id}
        HOME.mkdir(exist_ok=True, parents=True)
        _write_json(HOME / "active.json", m)
        return m


def active_run(ds: str) -> dict:
    title = D.dataset(ds)["title"]
    rid = active_map().get(ds)
    if not rid:
        raise D.InputError(f"No model is active for {title}. Train one in Model Lab first.")
    return run(rid)


# ------------------------------------------------------------------ scored files and decisions
def save_scores(meta: dict, table: pd.DataFrame) -> dict:
    meta = {**meta, "id": new_id("score"), "created": now()}
    _folder("scores", meta["id"], lambda p: (table.to_csv(p / "scores.csv", index=False),
                                             _write_json(p / "meta.json", meta)))
    return meta


def save_decision(rec: dict, table: pd.DataFrame) -> dict:
    rec = {**rec, "id": new_id("plan"), "created": now()}
    _folder("decisions", rec["id"], lambda p: (table.to_csv(p / "targets.csv", index=False),
                                               _write_json(p / "decision.json", rec)))
    return rec


def _item(kind, i, name) -> Path:
    p = HOME / kind / check_id(i) / name
    if not p.exists():
        raise D.InputError("That record does not exist")
    return p


def scores_file(i) -> Path:
    return _item("scores", i, "scores.csv")


def targets_file(i) -> Path:
    return _item("decisions", i, "targets.csv")


def score_meta(i) -> dict:
    return _read(_item("scores", i, "meta.json"))


def decision(i) -> dict:
    return _read(_item("decisions", i, "decision.json"))


def _list(kind, name):
    base = HOME / kind
    ps = [p / name for p in (base.iterdir() if base.exists() else []) if not p.name.startswith(".") and (p / name).exists()]
    return sorted((_read(p) for p in ps), key=lambda r: r["created"], reverse=True)


def score_sets() -> list[dict]:
    return _list("scores", "meta.json")


def decisions() -> list[dict]:
    return _list("decisions", "decision.json")
