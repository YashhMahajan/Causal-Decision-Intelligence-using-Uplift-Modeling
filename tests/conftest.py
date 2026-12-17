"""Shared fixtures for the decision-layer tests. Runs go to a temporary folder, never to uplift_runs/."""
import pytest

from src.causal_uplift import data as D
from src.causal_uplift import store, training


@pytest.fixture(scope="session")
def home(tmp_path_factory):
    old, store.HOME = store.HOME, tmp_path_factory.mktemp("runs")
    yield store.HOME
    store.HOME = old


@pytest.fixture(scope="session")
def run(home):
    if D.missing_files("hillstrom"):
        pytest.skip("processed Hillstrom data missing")
    return training.train({"dataset": "hillstrom", "outcome": "visit", "contrast": "any", "learner": "T"}, n_boot=50)
