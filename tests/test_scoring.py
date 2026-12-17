"""Raw-to-feature parity, validation, what-if and file scoring."""
import io

import numpy as np
import pandas as pd
import pytest

from src.causal_uplift import data as D
from src.causal_uplift import scoring, store

need_h = pytest.mark.skipif(bool(D.missing_files("hillstrom")), reason="processed Hillstrom data missing")
need_x5 = pytest.mark.skipif(bool(D.missing_files("x5")), reason="processed X5 data missing")


@pytest.mark.parametrize("ds", [pytest.param("hillstrom", marks=need_h), pytest.param("x5", marks=need_x5)])
def test_raw_rows_reproduce_prepared_features_exactly(ds):
    typed, err, _ = scoring.validate(ds, pd.read_csv(io.StringIO(scoring._raw_frame(ds).to_csv(index=False)), dtype=str))
    assert (err == "").all()
    assert np.array_equal(scoring.to_features(ds, typed), D.load(ds).test.X)


GOOD = {"recency": 3, "history": 300, "mens": 1, "womens": 0, "newbie": 0, "zip_code": "Urban", "channel": "Web"}


@need_h
def test_file_scores_equal_saved_scores_and_bad_rows_are_rejected(run):
    store.activate(run["id"])
    raw = scoring._raw_frame("hillstrom").head(50).copy()
    raw["visit"] = 1
    good = scoring.score_file("hillstrom", raw.to_csv(index=False).encode())
    out = pd.read_csv(store.scores_file(good["meta"]["id"]))
    assert np.allclose(out["estimated_lift"], store.test_scores(run["id"])["score"][:50])
    assert any("visit" in n for n in good["meta"]["notes"])
    raw = raw.astype(object)
    raw.iloc[0, raw.columns.get_loc("channel")] = "Fax"
    raw.iloc[1, raw.columns.get_loc("recency")] = "soon"
    raw.iloc[2, raw.columns.get_loc("history")] = None
    raw.iloc[3, raw.columns.get_loc("recency")] = 13
    bad = scoring.score_file("hillstrom", raw.to_csv(index=False).encode())
    assert bad["meta"]["rejected"] == 4 and bad["meta"]["scored"] == 46
    assert [e["row"] for e in bad["errors"]] == [2, 3, 4, 5]
    out = pd.read_csv(store.scores_file(bad["meta"]["id"]))
    assert out["estimated_lift"][:4].isna().all() and "Fax" not in out.to_csv()


@need_h
@pytest.mark.parametrize("raw,msg", [(b"", "empty"), (b"a,b\n1,2\n", "Missing columns"), (b"recency;history\n1;2\n", "commas"),
                                     (b"recency,history\n", "no customers"), (b"\xff\xfe\x00", "UTF-8")])
def test_unreadable_files_explain_themselves(run, raw, msg):
    with pytest.raises(D.InputError, match=msg):
        scoring.score_file("hillstrom", raw)


@need_h
def test_what_if(run):
    store.activate(run["id"])
    a, b = scoring.what_if("hillstrom", GOOD), scoring.what_if("hillstrom", {**GOOD, "recency": 12})
    assert a["tau"] != b["tau"] and a["p1"] - a["p0"] == pytest.approx(a["tau"])
    assert a["evidence"]["lo"] < a["evidence"]["hi"] and 0 <= a["percentile"] <= 1
    assert "range seen in training" in scoring.what_if("hillstrom", {**GOOD, "history": 90000})["warning"]
    with pytest.raises(D.InputError, match="Months since last purchase must be a whole number"):
        scoring.what_if("hillstrom", {**GOOD, "recency": 2.5})
    with pytest.raises(D.InputError, match="Unknown field"):
        scoring.what_if("hillstrom", {**GOOD, "spend": 10})


def test_x5_redemption_after_the_campaign_is_not_used():
    base = {"age": "40", "gender": "F", "first_issue_date": "2018-01-01"}
    rows = pd.DataFrame([{**base, "first_redeem_date": None}, {**base, "first_redeem_date": "2019-08-01"}], dtype=object)
    typed, err, _ = scoring.validate("x5", rows)
    X = scoring.to_features("x5", typed)
    assert (err == "").all() and np.array_equal(X[0], X[1])
