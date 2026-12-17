"""Loads what `causal_prep` produced, and describes each experiment for the UI."""
from __future__ import annotations

import hashlib
import json
import sys
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"
SEED = 20240501                 # same seed as causal_prep.config.RANDOM_SEED
QUICK_ROWS = 60_000

def _python() -> str:
    """The interpreter running the app, so printed commands fill the same environment."""
    exe = Path(sys.executable)
    s = str(exe.relative_to(ROOT)) if ROOT in exe.parents else str(exe)
    return f'"{s}"' if " " in s else s


PY = _python()
_INSTALL = f"{PY} -m pip install -e ."
_BINARY = "binary"
_AMOUNT = "amount"

DATASETS = {
    "hillstrom": {
        "title": "Hillstrom email", "unit_id": "customer_uid", "contact": "email", "currency": "$",
        "about": "64,000 customers sent a men's email, a women's email or nothing, at random.",
        "arm_col": "treatment_arm", "arms": ["control", "mens_email", "womens_email"],
        "arm_names": {"control": "No email", "mens_email": "Men's email", "womens_email": "Women's email"},
        "design": [1, 1, 1],
        "outcomes": {
            "visit": {"label": "Site visit", "kind": _BINARY},
            "conversion": {"label": "Purchase", "kind": _BINARY},
            "spend": {"label": "Spend", "kind": _AMOUNT},
        },
        "primary": "conversion",
        "contrasts": {
            "any": {"label": "Any email vs none", "arms": ["mens_email", "womens_email"]},
            "mens_email": {"label": "Men's email vs none", "arms": ["mens_email"]},
            "womens_email": {"label": "Women's email vs none", "arms": ["womens_email"]},
            "best": {"label": "Best email per customer", "arms": ["mens_email", "womens_email"], "multi": True},
        },
        "quick": False,
        "commands": [_INSTALL, f"{PY} -m causal_prep.run hillstrom"],
    },
    "x5": {
        "title": "X5 RetailHero", "unit_id": "client_uid", "contact": "SMS", "currency": "",
        "about": "200,039 loyalty-card clients, half sent an SMS at random.",
        "arm_col": "treatment_arm", "arms": ["control", "treated"],
        "arm_names": {"control": "No SMS", "treated": "SMS"}, "design": [1, 1],
        "outcomes": {"target": {"label": "Purchase", "kind": _BINARY}}, "primary": "target",
        "contrasts": {"any": {"label": "SMS vs none", "arms": ["treated"]}},
        "quick": False,
        "commands": [_INSTALL, f"{PY} -m causal_prep.run x5"],
    },
    "lenta": {
        "title": "Lenta grocery", "unit_id": "client_uid", "contact": "message", "currency": "",
        "about": "687,029 grocery clients, about three quarters contacted at random.",
        "arm_col": "treatment_arm", "arms": ["control", "treated"],
        "arm_names": {"control": "No message", "treated": "Message"}, "design": [1, 3],
        "outcomes": {"response_att": {"label": "Response", "kind": _BINARY}}, "primary": "response_att",
        "contrasts": {"any": {"label": "Message vs none", "arms": ["treated"]}},
        "quick": True,
        "commands": [_INSTALL, "bash scripts/fetch_lenta.sh", f"{PY} -m causal_prep.run lenta"],
    },
}


class InputError(ValueError):
    """Something the user can fix. The message is shown as is."""


class MissingData(InputError):
    def __init__(self, ds: str, missing: list[str]):
        self.commands = DATASETS[ds]["commands"]
        super().__init__(f"{DATASETS[ds]['title']} has not been prepared ({', '.join(missing)} missing). "
                         f"From the project folder run:  {' && '.join(self.commands)}")


def dataset(ds: str) -> dict:
    if ds not in DATASETS:
        raise InputError(f"Unknown dataset '{ds}'. Choose one of: {', '.join(DATASETS)}")
    return DATASETS[ds]


def files(ds: str) -> dict[str, Path]:
    return {"train": PROCESSED / ds / "train.parquet", "test": PROCESSED / ds / "test.parquet",
            "spec": ARTIFACTS / ds / "feature_spec.json"}


def missing_files(ds: str) -> list[str]:
    dataset(ds)
    return [f"{p.parent.name}/{p.name}" for p in files(ds).values() if not p.exists()]


def require(ds: str) -> None:
    miss = missing_files(ds)
    if miss:
        raise MissingData(ds, miss)


def feature_spec(ds: str) -> dict:
    dataset(ds)
    p = files(ds)["spec"]
    if not p.exists():
        raise MissingData(ds, [p.name])
    return json.loads(p.read_text())


def check_contract(spec: dict) -> list[str]:
    """Return the model features after proving none is an outcome, treatment or excluded column."""
    feats = list(spec["X_features"])
    banned = set(spec["outcome_cols"]) | set(spec["treatment_cols"]) | set(spec["excluded_from_X"])
    bad = sorted(banned & set(feats))
    if bad:
        raise RuntimeError(f"Leakage guard: {bad} are not pre-treatment features")
    return feats


@dataclass
class Split:
    X: np.ndarray
    arm: np.ndarray                 # index into DATASETS[ds]["arms"]; 0 is control
    y: dict[str, np.ndarray]
    ids: np.ndarray

    def __len__(self):
        return len(self.arm)

    def take(self, idx) -> "Split":
        return Split(self.X[idx], self.arm[idx], {k: v[idx] for k, v in self.y.items()}, self.ids[idx])


@dataclass
class Data:
    ds: str
    mode: str
    features: list[str]
    train: Split
    test: Split
    hash: str
    n_train_total: int


_lock = threading.RLock()
_cache: OrderedDict[tuple, Data] = OrderedDict()
_hashes: dict[tuple, str] = {}


def _stamp(ds):
    return tuple((p.stat().st_mtime_ns, p.stat().st_size) for p in files(ds).values())


def data_hash(ds: str) -> str:
    """Fingerprint of the exact train, test and feature list a model was built from."""
    require(ds)
    key = (ds, _stamp(ds))
    with _lock:
        if key not in _hashes:
            h = hashlib.sha256()
            for name in ("train", "test"):
                with open(files(ds)[name], "rb") as f:
                    for block in iter(lambda: f.read(1 << 22), b""):
                        h.update(block)
            h.update(json.dumps(feature_spec(ds)["X_features"]).encode())
            _hashes[key] = h.hexdigest()[:16]
        return _hashes[key]


def _read_split(ds: str, path: Path, feats: list[str], rows: np.ndarray | None, dtype) -> Split:
    """Read one parquet file in batches, so a sample never needs the whole table in memory."""
    info = DATASETS[ds]
    outs = list(info["outcomes"])
    pf = pq.ParquetFile(path)
    n = pf.metadata.num_rows
    keep = np.ones(n, bool)
    if rows is not None:
        keep = np.zeros(n, bool)
        keep[rows] = True
    m = int(keep.sum())
    X = np.empty((m, len(feats)), dtype=dtype)
    meta, at, pos = [], 0, 0
    for batch in pf.iter_batches(batch_size=65_536, columns=feats + outs + [info["arm_col"], info["unit_id"]]):
        k = keep[pos:pos + batch.num_rows]
        pos += batch.num_rows
        c = int(k.sum())
        if not c:
            continue
        for j, f in enumerate(feats):
            X[at:at + c, j] = batch.column(batch.schema.get_field_index(f)).to_numpy(zero_copy_only=False)[k]
        meta.append(batch.select(outs + [info["arm_col"], info["unit_id"]]).to_pandas()[k])
        at += c
    md = pd.concat(meta, ignore_index=True)
    arm = md[info["arm_col"]].astype(str).map({a: i for i, a in enumerate(info["arms"])})
    if arm.isna().any():
        raise RuntimeError(f"{path.name}: unexpected treatment arm label")
    return Split(X, arm.to_numpy(dtype=np.int8), {o: md[o].to_numpy(dtype=float) for o in outs},
                 md[info["unit_id"]].to_numpy())


def _quick_rows(ds: str, path: Path) -> np.ndarray:
    info = DATASETS[ds]
    md = pd.read_parquet(path, columns=[info["arm_col"], info["primary"]])
    if len(md) <= QUICK_ROWS:
        return np.arange(len(md))
    strata = md[info["arm_col"]].astype(str) + "|" + (md[info["primary"]] > 0).astype(str)
    idx, _ = train_test_split(np.arange(len(md)), train_size=QUICK_ROWS, random_state=SEED, stratify=strata)
    return np.sort(idx)


def load(ds: str, mode: str = "full") -> Data:
    """mode='quick' trains on a stratified sample of the train split. The test split is always whole."""
    info = dataset(ds)
    if mode not in ("full", "quick") or (mode == "quick" and not info["quick"]):
        raise InputError(f"Mode '{mode}' is not available for {info['title']}")
    require(ds)
    key = (ds, mode, _stamp(ds))
    with _lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
        feats = check_contract(feature_spec(ds))
        f = files(ds)
        dtype = np.float32 if ds == "lenta" else np.float64
        rows = _quick_rows(ds, f["train"]) if mode == "quick" else None
        d = Data(ds, mode, feats, _read_split(ds, f["train"], feats, rows, dtype),
                 _read_split(ds, f["test"], feats, None, dtype), data_hash(ds),
                 pq.ParquetFile(f["train"]).metadata.num_rows)
        _cache[key] = d
        while len(_cache) > 3:
            _cache.popitem(last=False)
        return d


def contrast(ds: str, cid: str) -> dict:
    c = dataset(ds)["contrasts"].get(cid)
    if c is None:
        raise InputError(f"Unknown comparison '{cid}' for {DATASETS[ds]['title']}")
    return c


def outcome(ds: str, oid: str) -> dict:
    o = dataset(ds)["outcomes"].get(oid)
    if o is None:
        raise InputError(f"Unknown outcome '{oid}' for {DATASETS[ds]['title']}")
    return o


def arm_indices(ds: str, cid: str) -> list[int]:
    return [DATASETS[ds]["arms"].index(a) for a in contrast(ds, cid)["arms"]]
