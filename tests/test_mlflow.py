"""Tracking and registry, each test with an empty sqlite store in pytest's temporary folder."""

from pathlib import Path

import mlflow
import numpy as np
import pytest
from test_model import toy_model_rows

from retail_demand_forecasting.model import fit, predict
from retail_demand_forecasting.registry import (
    log_demand_model,
    promote_if_better,
    register,
    serving_input,
)
from retail_demand_forecasting.tracking import log_backtest, setup


@pytest.fixture(autouse=True)
def empty_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point MLflow at a new sqlite file; the repo's mlflow.db is never touched."""
    monkeypatch.chdir(tmp_path)  # model files are written under the working directory
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'test.db'}")
    setup("test")


def test_logged_run_can_be_found_again() -> None:
    with mlflow.start_run():
        log_backtest({"model": "baseline"}, {"wmae": 32.1}, {"validation": "v1"})
    runs = mlflow.search_runs(filter_string="tags.validation = 'v1'")
    assert runs.loc[0, "params.model"] == "baseline"
    assert runs.loc[0, "metrics.wmae"] == pytest.approx(32.1)


def test_loaded_champion_predicts_like_the_booster() -> None:
    rows = toy_model_rows(300)
    booster = fit(rows, "competition", num_rounds=20, params={"min_data_in_leaf": 5})
    with mlflow.start_run():
        log_backtest({}, {"wmae": 10.0}, {"validation": "v1"})
        uri = log_demand_model(booster, "competition", rows)
    assert promote_if_better(register(uri, "toy"))  # the first version becomes champion

    champion = mlflow.pyfunc.load_model("models:/demand@champion")
    got = np.asarray(champion.predict(serving_input(rows, "competition")))
    assert got == pytest.approx(predict(booster, rows, "competition").to_numpy())


def test_worse_challenger_does_not_take_champion() -> None:
    rows = toy_model_rows(300)
    booster = fit(rows, "competition", num_rounds=5, params={"min_data_in_leaf": 5})
    versions = []
    for score in (10.0, 12.0):  # the second version scores worse
        with mlflow.start_run():
            log_backtest({}, {"wmae": score}, {"validation": "v1"})
            versions.append(register(log_demand_model(booster, "competition", rows), ""))
    assert promote_if_better(versions[0])
    assert not promote_if_better(versions[1])
    aliases = mlflow.MlflowClient().get_registered_model("demand").aliases
    assert {k: str(v) for k, v in aliases.items()} == {
        "champion": versions[0],
        "challenger": versions[1],
    }
