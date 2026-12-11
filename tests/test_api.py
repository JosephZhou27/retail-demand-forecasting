"""The API with a toy model and a toy forecasts table: no real data, no mlflow.db needed."""

from collections.abc import Iterator

import mlflow
import pytest
from fastapi.testclient import TestClient
from test_batch import AS_OF, toy_forecasts
from test_model import toy_model_rows

from retail_demand_forecasting.api import app
from retail_demand_forecasting.batch import write
from retail_demand_forecasting.model import fit
from retail_demand_forecasting.registry import log_demand_model, serving_input
from retail_demand_forecasting.tracking import setup


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> Iterator[TestClient]:
    """A toy model saved in a temporary MLflow store, and a toy forecasts table."""
    tmp = tmp_path_factory.mktemp("api")
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(tmp)  # MLflow writes model files under the working directory
        mp.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp / 'test.db'}")
        setup("test")
        booster = fit(toy_model_rows(300), "competition", num_rounds=5,
                      params={"min_data_in_leaf": 5})  # fmt: skip
        with mlflow.start_run():
            model_uri = log_demand_model(booster, "competition", toy_model_rows(300))
        write(toy_forecasts(), AS_OF, tmp / "f.duckdb")
        mp.setenv("MODEL_URI", model_uri)  # what the app reads at startup
        mp.setenv("FORECASTS_DB", str(tmp / "f.duckdb"))
        with TestClient(app) as client:  # `with` runs the startup code (loads the model)
            yield client


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_forecast_found_and_not_found(client: TestClient) -> None:
    body = client.get("/forecast/1").json()
    assert body["model_version"] == "2"
    assert len(body["days"]) == 14
    assert client.get("/forecast/999").status_code == 404  # no such product


def test_bad_input_gets_422(client: TestClient) -> None:
    assert client.get("/forecast/abc").status_code == 422  # not a number
    assert client.get("/forecast/1?as_of=2024-13-01").status_code == 422  # no month 13
    assert client.post("/predict", json={"rows": []}).status_code == 422  # empty list
    assert client.post("/predict", json={"rows": [{"h": 3}]}).status_code == 422  # columns missing
    row = serving_input(toy_model_rows(1), "competition").to_dict(orient="records")[0]
    assert client.post("/predict", json={"rows": [{**row, "h": "abc"}]}).status_code == 422


def test_predict_returns_one_number_per_row(client: TestClient) -> None:
    rows = serving_input(toy_model_rows(3), "competition").to_dict(orient="records")
    rows[0]["mean_14"] = None  # JSON null: an unknown number is allowed (LightGBM handles NaN)
    response = client.post("/predict", json={"rows": rows})
    assert response.status_code == 200
    forecasts = response.json()["forecasts"]
    assert len(forecasts) == 3
    assert all(f >= 0 for f in forecasts)
