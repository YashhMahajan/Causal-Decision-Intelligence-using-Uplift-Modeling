"""Metrics, leakage, multi-arm models, storage and the Lenta path."""
import numpy as np
import pandas as pd
import pytest

from src.causal_uplift import data as D
from src.causal_uplift import metrics as M
from src.causal_uplift import store, training
from src.causal_uplift.models import UpliftModel
from src.evaluation.uplift_metrics import incremental_curve, qini_coefficient

need_h = pytest.mark.skipif(bool(D.missing_files("hillstrom")), reason="processed Hillstrom data missing")


def _rct(n=20000, seed=0):
    r = np.random.default_rng(seed)
    x, t = r.normal(size=n), r.integers(0, 2, n)
    tau = np.where(x > 0, 0.2, -0.05)
    return x, t, (r.random(n) < 0.3 + t * tau).astype(float), tau


def test_metrics_match_hand_calculation():
    # 100 treated and 100 control. Treated buy only in the top half by score, control never.
    score = np.repeat(np.arange(100, 0, -1), 2).astype(float)
    t = np.tile([1, 0], 100)
    y = ((t == 1) & (score > 50)).astype(float)
    m = M.evaluate(score, t, y, n_boot=20)
    k = np.linspace(0, 1, 101)
    expect = np.minimum(k, 0.5)                          # lift is 1 up to half the list, then nothing is added
    assert np.allclose(m["curve"], expect, atol=1e-9)
    assert m["auuc"]["value"] == pytest.approx(0.375, abs=1e-9)
    assert m["auuc"]["random"] == pytest.approx(0.25)
    assert m["qini"]["value"] == pytest.approx(0.125)
    assert {u["k"]: u["value"] for u in m["uplift_at"]} == pytest.approx({10: 1, 20: 1, 30: 1, 50: 1})
    assert m["deciles"][0]["obs"] == 1 and m["deciles"][-1]["obs"] == 0


def test_metrics_agree_with_existing_library():
    x, t, y, tau = _rct()
    m = M.evaluate(x, t, y, n_boot=10)
    old = incremental_curve(x, t, y) / len(x)
    assert np.allclose(m["curve"], old, atol=1e-9)
    assert m["qini"]["value"] == pytest.approx(qini_coefficient(old), abs=1e-9)


def test_verdicts_for_good_random_reversed_and_constant_scores():
    x, t, y, tau = _rct()
    assert M.evaluate(tau + 1e-6 * x, t, y, 100)["verdict"] == "beats"
    assert M.evaluate(-tau, t, y, 100)["verdict"] == "worse"
    assert M.evaluate(np.random.default_rng(5).normal(size=len(x)), t, y, 100)["verdict"] == "unproven"
    flat = M.evaluate(np.zeros(len(x)), t, y, 50)
    assert flat["flat"] and flat["verdict"] == "unproven"


def test_bootstrap_interval_covers_truth_about_as_often_as_it_says():
    hits = 0
    for s in range(40):
        x, t, y, tau = _rct(3000, seed=s)
        a = M.evaluate(x, t, y, 120, seed=s)["uplift_at"][3]
        hits += a["lo"] <= 0.2 <= a["hi"]               # true lift in the top half is 0.2
    assert hits >= 34


def test_ties_are_not_broken_by_file_order():
    t = np.tile([1, 0], 500)
    y = np.r_[np.ones(500), np.zeros(500)] * t           # every responder sits at the top of the file
    assert abs(M.evaluate(np.zeros(1000), t, y, 10)["qini"]["value"]) < 0.06


def test_arm_policy_finds_a_useful_choice_of_arm():
    r = np.random.default_rng(0)
    x, arm = r.normal(size=30000), r.integers(0, 3, 30000)
    best = np.where(x > 0, 1, 2)
    y = (r.random(30000) < 0.1 + 0.2 * ((arm == best) & (arm > 0))).astype(float)
    p = M.arm_policy(arm, best, y, [1, 2], 1, 100)
    assert p["policy"]["value"] == pytest.approx(0.2, abs=0.02) and p["gain"]["lo"] > 0


@pytest.mark.parametrize("ds", list(D.DATASETS))
def test_features_hold_no_outcome_or_treatment(ds):
    spec = D.feature_spec(ds)
    assert D.check_contract(spec) == spec["X_features"]
    with pytest.raises(RuntimeError, match="Leakage"):
        D.check_contract({**spec, "X_features": spec["X_features"] + [spec["primary_outcome"]]})


@need_h
def test_model_never_sees_the_test_split(home, monkeypatch):
    cfg = {"dataset": "hillstrom", "outcome": "visit", "contrast": "best", "learner": "X"}
    d = D.load("hillstrom")
    assert not set(d.train.ids) & set(d.test.ids)
    a = store.test_scores(training.train(cfg, n_boot=5)["id"])
    r = np.random.default_rng(0).permutation(len(d.test))
    shuffled = D.Split(d.test.X, d.test.arm[r], {k: v[r] for k, v in d.test.y.items()}, d.test.ids)
    monkeypatch.setattr(D, "load", lambda ds, mode="full": D.Data(ds, mode, d.features, d.train, shuffled, d.hash, d.n_train_total))
    b = store.test_scores(training.train(cfg, n_boot=5)["id"])
    assert np.array_equal(a["score"], b["score"])        # scrambling test outcomes and arms changes no score


@need_h
def test_training_is_reproducible_and_matches_the_original_app(run):
    from gui.engine import ENGINE
    again = training.train({"dataset": "hillstrom", "outcome": "visit", "contrast": "any", "learner": "T"}, n_boot=50)
    assert store.run(again["id"])["metrics"]["qini"] == store.run(run["id"])["metrics"]["qini"]
    ENGINE.load()
    from src.learners.meta import LEARNERS
    old = LEARNERS["T"]().fit(ENGINE.train[ENGINE.features].values, ENGINE.train["T"].values, ENGINE.train["visit"].values)
    assert np.allclose(old.predict(ENGINE.test[ENGINE.features].values)["tau"], store.test_scores(run["id"])["score"])


def test_three_arm_model_recommends_the_better_arm():
    r = np.random.default_rng(1)
    X, arm = r.normal(size=(30000, 2)), r.integers(0, 3, 30000)
    best = np.where(X[:, 0] > 0, 1, 2)
    y = (r.random(30000) < 0.1 + 0.25 * ((arm == best) & (arm > 0))).astype(float)
    p = UpliftModel("T", "binary", [[1], [2]]).fit(X[:20000], arm[:20000], y[:20000]).predict(X[20000:])
    assert (p["pick"] + 1 == best[20000:]).mean() > 0.95
    assert np.allclose(p["tau"], p["tau_all"].max(1)) and np.allclose(p["p1"] - p["p0"], p["tau"])


@need_h
def test_run_is_saved_with_config_hash_metrics_and_activated(run):
    r = store.run(run["id"])
    assert r["config"]["data_hash"] == D.data_hash("hillstrom") and r["config"]["seed"] == D.SEED and not r["warnings"]
    assert {"qini", "auuc", "uplift_at", "validation"} <= set(r["metrics"])
    assert "hillstrom" in store.active_map()
    for bad in ("../../etc", "", None, "20260101-000000-t-zzzz"):
        with pytest.raises(D.InputError):
            store.run(bad)


@need_h
def test_changed_data_is_reported(run, monkeypatch):
    monkeypatch.setattr(D, "data_hash", lambda ds: "something-else")
    assert "Retrain" in store.run(run["id"])["warnings"][0]


# The Lenta download is blocked, so its path runs on a generated stand-in with the real columns.
def test_lenta_quick_mode_on_a_stand_in_with_the_real_schema(home, tmp_path, monkeypatch):
    feats = D.feature_spec("lenta")["X_features"]
    r = np.random.default_rng(0)
    (tmp_path / "lenta").mkdir()
    for name, n in (("train", 6000), ("test", 2000)):
        X = pd.DataFrame(r.normal(size=(n, len(feats))), columns=feats)
        t = (r.random(n) < 0.75).astype(int)
        X.insert(0, "client_uid", np.arange(n) + (0 if name == "train" else 10**6))
        X = pd.concat([X, pd.DataFrame({"treatment_arm": np.where(t, "treated", "control"), "T": t,
                                        "response_att": (r.random(n) < 0.1 + 0.05 * t).astype(int)})], axis=1)
        X.to_parquet(tmp_path / "lenta" / f"{name}.parquet")
    monkeypatch.setattr(D, "PROCESSED", tmp_path)
    monkeypatch.setattr(D, "QUICK_ROWS", 3000)
    c = training.train({"dataset": "lenta", "learner": "S"}, n_boot=10)
    assert c["mode"] == "quick" and c["n_train"] == 3000 and c["n_train_total"] == 6000 and c["n_test"] == 2000
    q, f = D.load("lenta", "quick"), D.load("lenta", "full")
    src = pd.read_parquet(tmp_path / "lenta" / "train.parquet").set_index("client_uid")
    assert np.allclose(q.train.X, src.loc[q.train.ids, feats].to_numpy(), atol=1e-6)
    assert len(f.train) == 6000 and abs(q.train.y["response_att"].mean() - f.train.y["response_att"].mean()) < 0.001


def test_missing_data_names_the_commands(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "PROCESSED", tmp_path)
    with pytest.raises(D.MissingData, match="causal_prep.run lenta") as e:
        D.load("lenta", "quick")
    assert "bash scripts/fetch_lenta.sh" in e.value.commands
