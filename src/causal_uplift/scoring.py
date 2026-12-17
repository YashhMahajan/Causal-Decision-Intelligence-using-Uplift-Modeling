"""Scores customers described by their raw, pre-contact attributes.

The raw-to-feature step repeats the derivations in `causal_prep.datasets.<name>.clean` and then
applies the committed, train-fitted preprocessor. Tests check it reproduces the prepared held-out
features exactly, so the two cannot drift apart unnoticed."""
from __future__ import annotations

import io
import threading
import warnings

import joblib
import numpy as np
import pandas as pd

from . import data as D
from . import store

MAX_ROWS = 200_000
MAX_BYTES = 60 * 1024 * 1024
ID_COLUMNS = ("customer_id", "customer_uid", "client_id", "client_uid", "id")
X5_REF = pd.Timestamp("2019-03-16")            # causal_prep.datasets.x5.REF_DATE

_FLAG = {"type": "flag", "required": True}
FIELDS = {
    "hillstrom": {
        "recency": {"label": "Months since last purchase", "type": "int", "min": 1, "max": 12, "required": True},
        "history": {"label": "Spent in past 12 months ($)", "type": "number", "min": 0.01, "max": 1e6, "required": True},
        "mens": {"label": "Bought men's items", **_FLAG},
        "womens": {"label": "Bought women's items", **_FLAG},
        "newbie": {"label": "New in the past 12 months", **_FLAG},
        "zip_code": {"label": "Area", "type": "choice", "choices": ["Urban", "Suburban", "Rural"], "required": True,
                     "aliases": {"Surburban": "Suburban"}},
        "channel": {"label": "Usual channel", "type": "choice", "choices": ["Web", "Phone", "Multichannel"], "required": True},
    },
    "x5": {
        "age": {"label": "Age", "type": "number", "min": 14, "max": 99, "required": False, "soft": True},
        "gender": {"label": "Gender", "type": "choice", "choices": ["F", "M", "U"], "required": False,
                   "names": {"F": "Female", "M": "Male", "U": "Unknown"}},
        "first_issue_date": {"label": "Card issued", "type": "date", "max": "2019-03-15", "required": True},
        "first_redeem_date": {"label": "First points redeemed", "type": "date", "required": False,
                              "help": "Leave empty if never. Dates after the campaign are ignored."},
    },
}
_LENTA_MAIN = {
    "age": {"label": "Age", "type": "number", "min": 14, "max": 99, "required": False, "soft": True},
    "gender": {"label": "Gender", "type": "choice", "choices": ["F", "M", "unknown"], "required": False,
               "aliases": {"Ж": "F", "М": "M", "Не определен": "unknown"}},
    "children": {"label": "Children", "type": "number", "required": False},
    "months_from_register": {"label": "Months since registration", "type": "number", "required": False},
    "main_format": {"label": "Main store format (0 or 1)", "type": "number", "required": False},
}
_lock = threading.RLock()
_pre: dict[str, object] = {}
_raw: dict[str, pd.DataFrame] = {}


def preprocessor(ds: str):
    with _lock:
        if ds not in _pre:
            p = D.ARTIFACTS / ds / "preprocessor.joblib"
            if not p.exists():
                raise D.MissingData(ds, [p.name])
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    _pre[ds] = joblib.load(p)
            except Exception as e:
                raise D.InputError(f"The saved preprocessor for {D.DATASETS[ds]['title']} can't be opened with the installed "
                                   f"scikit-learn ({type(e).__name__}). Use Python 3.11 or newer, or rebuild it with: "
                                   + " && ".join(D.DATASETS[ds]["commands"])) from e
        return _pre[ds]


def fields(ds: str) -> dict:
    D.dataset(ds)
    if ds != "lenta":
        return FIELDS[ds]
    num = next(c for n, _, c in preprocessor(ds).transformers_ if n == "num")
    return {**_LENTA_MAIN, **{c: {"label": c, "type": "number", "required": False} for c in num if c not in _LENTA_MAIN}}


def schema(ds: str) -> dict:
    f = fields(ds)
    main = list(_LENTA_MAIN) if ds == "lenta" else list(f)
    return {"fields": [{"id": k, **f[k]} for k in main], "n_other": len(f) - len(main), "columns": list(f),
            "ranges": train_ranges(ds)}


def train_ranges(ds: str) -> dict:
    """Min and max seen in training, for raw numeric fields that are also model features."""
    if not D.files(ds)["train"].exists():
        return {}
    cols = [c for c in fields(ds) if c in ("recency", "history", "age", "children", "months_from_register")]
    if not cols:
        return {}
    df = pd.read_parquet(D.files(ds)["train"], columns=cols)
    return {c: [float(df[c].min()), float(df[c].max())] for c in cols}


def to_features(ds: str, raw: pd.DataFrame) -> np.ndarray:
    """raw: validated columns from `fields(ds)`."""
    df = raw.copy()
    if ds == "hillstrom":
        df["history_log1p"] = np.log1p(df["history"].astype(float))
        df["bought_both"] = ((df["mens"] == 1) & (df["womens"] == 1)).astype("int8")
    else:
        age = pd.to_numeric(df["age"], errors="coerce").astype(float)
        df["age_invalid"] = (~age.between(14, 99)).astype("int8")
        df["age"] = age.where(age.between(14, 99))
        df["gender"] = df["gender"].replace({"U": "unknown"}).fillna("unknown")
    if ds == "x5":
        issue, redeem = df["first_issue_date"], df["first_redeem_date"]
        df["tenure_days"] = (X5_REF - issue).dt.days.astype(float)
        df["issue_month"] = issue.dt.month.astype(float)
        ok = redeem.notna() & (redeem <= X5_REF) & (redeem >= issue)
        df["has_redeemed_pre"] = ok.astype("int8")
        df["days_since_first_redeem"] = (X5_REF - redeem.where(ok)).dt.days.astype(float)
        df["redeem_info_missing"] = (~ok).astype("int8")
    ct = preprocessor(ds)
    for c in ct.feature_names_in_:          # columns the fitted object saw but drops (ids, outcomes)
        if c not in df:
            df[c] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        X = ct.transform(df[list(ct.feature_names_in_)])
    return X[D.feature_spec(ds)["X_features"]].to_numpy(dtype=float)


# ------------------------------------------------------------------ validation
def validate(ds: str, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Returns (typed columns, error text per row, warning text per row). Empty text means fine."""
    spec = fields(ds)
    absent = [c for c in spec if c not in df.columns]
    if absent:
        show = ", ".join(absent[:8]) + (f" and {len(absent) - 8} more" if len(absent) > 8 else "")
        raise D.InputError(f"Missing column{'s' if len(absent) > 1 else ''}: {show}. Download the template to see the expected layout.")
    n = len(df)
    err = pd.Series([""] * n, index=df.index, dtype=object)
    warn = err.copy()

    def add(to, mask, msg):
        mask = np.asarray(mask, bool)
        if mask.any():
            to[mask] = to[mask].where(to[mask] == "", to[mask] + "; ") + msg

    out = {}
    for c, f in spec.items():
        v = df[c]
        if v.dtype == object or isinstance(v.dtype, pd.StringDtype):
            v = v.astype(object).map(lambda x: x.strip() if isinstance(x, str) else x)
            v = v.where(v != "", None)
        blank = v.isna()
        if f["required"]:
            add(err, blank, f"{c} is empty")
        if f["type"] in ("int", "number", "flag"):
            num = pd.to_numeric(v, errors="coerce").astype(float)
            bad = ~blank & ~np.isfinite(num)
            add(err, bad, f"{c} is not a number")
            good = ~blank & ~bad
            if f["type"] == "flag":
                add(err, good & ~num.isin([0, 1]), f"{c} must be 0 or 1")
            elif f["type"] == "int":
                add(err, good & (num % 1 != 0), f"{c} must be a whole number")
            lo, hi = f.get("min"), f.get("max")
            if lo is not None:
                out_of = good & ~num.between(lo, hi)
                add(warn if f.get("soft") else err, out_of,
                    f"{c} outside {lo:g} to {hi:g}" + (", treated as unknown" if f.get("soft") else ""))
            out[c] = num
        elif f["type"] == "choice":
            s = v.astype(object).replace(f.get("aliases", {}))
            add(err, ~blank & ~s.isin(f["choices"]), f"{c} must be one of {', '.join(f['choices'])}")
            out[c] = s
        else:
            d = pd.to_datetime(v, errors="coerce", format="ISO8601").astype("datetime64[ns]")
            add(err, ~blank & d.isna(), f"{c} is not a date (use YYYY-MM-DD)")
            if f.get("max"):
                add(err, d.notna() & (d >= pd.Timestamp(f["max"]) + pd.Timedelta(days=1)), f"{c} is after {f['max']}")
            out[c] = d
    res = pd.DataFrame(out, index=df.index)
    if ds == "hillstrom":
        add(warn, (res["mens"] == 0) & (res["womens"] == 0), "no men's or women's purchase, a mix not seen in the experiment")
    for c, (lo, hi) in train_ranges(ds).items():
        if not spec[c].get("soft"):
            add(warn, (err == "") & res[c].notna() & ~res[c].between(lo, hi), f"{c} outside the range seen in training")
    return res, err, warn


def read_csv(raw: bytes) -> pd.DataFrame:
    if not raw.strip():
        raise D.InputError("The file is empty")
    if len(raw) > MAX_BYTES:
        raise D.InputError(f"The file is larger than {MAX_BYTES // 1024 // 1024} MB. Split it and upload the parts.")
    try:
        df = pd.read_csv(io.BytesIO(raw), dtype=str, encoding="utf-8-sig", nrows=MAX_ROWS + 1, skipinitialspace=True)
    except UnicodeDecodeError:
        raise D.InputError("The file is not UTF-8 text. Export it as CSV UTF-8.") from None
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as e:
        raise D.InputError(f"The file can't be read as CSV: {e}") from None
    df.columns = [str(c).strip() for c in df.columns]
    if df.shape[1] == 1 and (";" in df.columns[0] or "\t" in df.columns[0]):
        raise D.InputError("The columns are not separated by commas. Export the file as comma-separated CSV.")
    if not len(df):
        raise D.InputError("The file has a header but no customers")
    if len(df) > MAX_ROWS:
        raise D.InputError(f"The file has more than {MAX_ROWS:,} rows. Split it and upload the parts.")
    return df


# ------------------------------------------------------------------ scoring
def _arm_name(ds, label):
    info = D.DATASETS[ds]
    return info["arm_names"].get(label) or info["contrasts"][label]["label"].split(" vs ")[0]


def predict(run: dict, X: np.ndarray) -> dict:
    c = run["config"]
    if X.shape[1] != len(c["features"]) or c["features"] != D.feature_spec(c["dataset"])["X_features"]:
        raise D.InputError("The feature list changed since this model was trained. Train it again in Model Lab.")
    return store.model(c["id"]).predict(X)


def evidence(run: dict, score: float) -> dict:
    """What the experiment measured for held-out customers with a similar score."""
    bands = run["metrics"]["bands"]
    b = next((b for b in bands if score >= b["min_score"]), bands[-1])
    return {**b, "of": len(bands)}


def what_if(ds: str, values: dict) -> dict:
    run = store.active_run(ds)
    spec = fields(ds)
    unknown = [k for k in values if k not in spec]
    if unknown:
        raise D.InputError(f"Unknown field: {unknown[0]}")
    row = pd.DataFrame([{c: values.get(c) for c in spec}], dtype=object)
    typed, err, warn = validate(ds, row)
    if err.iloc[0]:
        parts = [next((f["label"] + m[len(c):] for c, f in spec.items() if m.startswith(c + " ")), m) for m in err.iloc[0].split("; ")]
        raise D.InputError(". ".join(parts) + ".")
    p = predict(run, to_features(ds, typed))
    labels = run["config"]["arm_labels"]
    s = float(p["tau"][0])
    held = store.test_scores(run["config"]["id"])["score"].to_numpy()
    return {"p0": float(p["p0"][0]), "p1": float(p["p1"][0]), "tau": s,
            "arm": _arm_name(ds, labels[int(p["pick"][0])]),
            "arms": [{"name": _arm_name(ds, a), "tau": float(p["tau_all"][0, i])} for i, a in enumerate(labels)],
            "percentile": float((held < s).mean() + (held == s).mean() / 2), "evidence": evidence(run, s),
            "warning": warn.iloc[0] or None, "run": run["config"]["id"]}


def score_file(ds: str, raw: bytes, filename: str = "upload.csv") -> dict:
    run = store.active_run(ds)
    df = read_csv(raw)
    typed, err, warn = validate(ds, df)
    ok = (err == "").to_numpy()
    id_col = next((c for c in df.columns if c.lower() in ID_COLUMNS), None)
    ids = df[id_col].fillna("") if id_col else pd.Series(np.arange(1, len(df) + 1).astype(str))
    out = pd.DataFrame({"customer_id": ids.to_numpy(), "row": np.arange(2, len(df) + 2)})
    for c in ("predicted_without_contact", "predicted_with_contact", "estimated_lift"):
        out[c] = np.nan
    out["recommended_contact"] = ""
    out["similar_score_group"] = pd.array([None] * len(out), dtype="Int64")
    if ok.any():
        p = predict(run, to_features(ds, typed[ok]))
        names = np.array([_arm_name(ds, a) for a in run["config"]["arm_labels"]])
        out.loc[ok, "predicted_without_contact"] = p["p0"]
        out.loc[ok, "predicted_with_contact"] = p["p1"]
        out.loc[ok, "estimated_lift"] = p["tau"]
        out.loc[ok, "recommended_contact"] = np.where(p["tau"] > 0, names[p["pick"]], "Do not contact")
        mins = np.array([b["min_score"] for b in run["metrics"]["bands"]])
        out.loc[ok, "similar_score_group"] = np.minimum((p["tau"][:, None] < mins).sum(1), len(mins) - 1) + 1
    out["status"] = np.where(ok, "scored", "rejected")
    out["error"], out["warning"] = err.to_numpy(), warn.to_numpy()
    notes = []
    if id_col is None:
        notes.append("No id column found (customer_id, client_id or id), so rows are numbered.")
    elif df[id_col].duplicated().any():
        notes.append(f"{int(df[id_col].duplicated().sum()):,} repeated values in {id_col}. Each row was scored separately.")
    spec = D.feature_spec(ds)
    late = [c for c in df.columns if c in set(spec["outcome_cols"]) | set(spec["treatment_cols"]) | {"segment", "group"}]
    if late:
        notes.append(f"Ignored {', '.join(late)}: known only after the contact, so never used for scoring.")
    extra = [c for c in df.columns if c not in fields(ds) and c not in late and c != id_col]
    if extra:
        notes.append(f"Ignored {len(extra)} unrelated column{'s' if len(extra) > 1 else ''}: {', '.join(extra[:5])}.")
    sc = out.loc[ok, "estimated_lift"]
    meta = store.save_scores({
        "dataset": ds, "run": run["config"]["id"], "version": run["config"]["version"], "file": filename[:120],
        "rows": len(df), "scored": int(ok.sum()), "rejected": int((~ok).sum()), "warned": int(((warn != "") & ok).sum()),
        "notes": notes, "mean_lift": float(sc.mean()) if len(sc) else None,
        "share_positive": float((sc > 0).mean()) if len(sc) else None}, out)
    bad = out.loc[~ok, ["row", "customer_id", "error"]].head(20).to_dict("records")
    top = out[ok].sort_values("estimated_lift", ascending=False, kind="stable").head(10)
    return {"meta": meta, "errors": bad, "preview": top.drop(columns=["error", "status"]).astype(object).to_dict("records")}


# ------------------------------------------------------------------ real examples and the template
def _raw_frame(ds: str) -> pd.DataFrame:
    """Raw rows of held-out customers."""
    with _lock:
        if ds not in _raw:
            D.require(ds)
            unit = D.DATASETS[ds]["unit_id"]
            ids = pd.read_parquet(D.files(ds)["test"], columns=[unit])[unit]
            if ds == "hillstrom":
                p = D.ROOT / "data/raw/hillstrom/hillstrom.csv"
                if not p.exists():
                    p = next((D.ROOT / "datasets/phase 1 - Main Development").glob("Kevin_Hillstrom*.csv"))
                df = pd.read_csv(p).iloc[ids.to_numpy()]
                df["zip_code"] = df["zip_code"].replace({"Surburban": "Suburban"})
            elif ds == "x5":
                p = D.ROOT / "datasets/phase 2 - generalization/x5-retail-hero-uplift-raw-data/clients.csv"
                df = pd.read_csv(p).set_index("client_id").loc[ids.to_numpy()]
            else:
                p = D.ROOT / "data/interim/lenta/lenta_clean.parquet"
                if not p.exists():
                    raise D.MissingData(ds, [p.name])
                df = pd.read_parquet(p, columns=[unit, *fields(ds)]).set_index(unit).loc[ids.to_numpy()[:5000]]
            df = df.reset_index(drop=True)
            df.insert(0, "customer_id", ids.to_numpy()[:len(df)])
            _raw[ds] = df[["customer_id", *fields(ds)]]
        return _raw[ds]


def example(ds: str, seed: int) -> dict:
    df = _raw_frame(ds)
    r = df.iloc[int(np.random.default_rng(abs(int(seed))).integers(len(df)))].astype(object)
    spec = fields(ds)
    vals = {k: (None if pd.isna(v) else v[:10] if spec[k]["type"] == "date" else v) for k, v in r.items() if k != "customer_id"}
    return store.jsonable({"customer_id": r["customer_id"], "values": vals})


def template(ds: str, rows: int = 25) -> str:
    return _raw_frame(ds).head(rows).to_csv(index=False)
