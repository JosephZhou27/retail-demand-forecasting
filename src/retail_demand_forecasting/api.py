"""Forecast API: look up precomputed forecasts, or run the model on feature rows sent in.

Run at the repo root:  uv run uvicorn retail_demand_forecasting.api:app --reload
Then open http://127.0.0.1:8000/docs
"""

import datetime as dt
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

import duckdb
import mlflow
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Path, Request
from mlflow.exceptions import MlflowException
from pydantic import BaseModel, Field

from retail_demand_forecasting.batch import to_model_input
from retail_demand_forecasting.tracking import setup


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Code before `yield` runs once at startup, so the model is loaded once, not per request.
    Settings come from environment variables; the defaults are for your laptop."""
    setup()  # MLflow: where the registry is
    app.state.model = mlflow.pyfunc.load_model(
        os.environ.get("MODEL_URI", "models:/demand@champion")
    )
    app.state.db = os.environ.get("FORECASTS_DB", "data/forecasts.duckdb")
    yield  # the app serves requests here; code after it would run at shutdown


app = FastAPI(title="Demand forecast API", lifespan=lifespan)


# --- What goes in and out (pydantic checks types; FastAPI turns them into the /docs page) ---
class DayForecast(BaseModel):
    date: dt.date
    forecast: float


class ForecastOut(BaseModel):
    unique_id: int
    warehouse: str
    name: str
    as_of: dt.date
    model_version: str
    days: list[DayForecast]


class PredictIn(BaseModel):
    rows: list[dict[str, float | str | None]] = Field(min_length=1, max_length=1000)


class PredictOut(BaseModel):
    forecasts: list[float]


# --- Endpoints ---
@app.get("/health")
def health() -> dict[str, str]:
    """For the platform: is the service up? (It only answers once the model has loaded.)"""
    return {"status": "ok"}


@app.get("/forecast/{unique_id}")
def get_forecast(
    unique_id: Annotated[int, Path(ge=0)],  # from the URL; must be a whole number >= 0
    request: Request,
    as_of: dt.date | None = None,  # optional ?as_of=2024-06-02; default = the latest run
) -> ForecastOut:
    """The 14 days the batch job wrote for one product (read, not recomputed)."""
    with duckdb.connect(request.app.state.db, read_only=True) as con:
        rows = con.execute(
            """
            select * from forecasts
            where unique_id = $id
              and as_of = coalesce($as_of,  -- the date asked for, else the latest one
                                   (select max(as_of) from forecasts where unique_id = $id))
            order by date
            """,
            {"id": unique_id, "as_of": as_of},
        ).df()
    if rows.empty:
        raise HTTPException(status_code=404, detail=f"no forecast for product {unique_id}")
    first = rows.iloc[0]
    return ForecastOut(
        unique_id=unique_id,
        warehouse=first["warehouse"],
        name=first["name"],
        as_of=first["as_of"],
        model_version=first["model_version"],
        days=[
            DayForecast(date=d, forecast=round(f, 2))
            for d, f in zip(rows["date"], rows["forecast"], strict=True)
        ],
    )


@app.post("/predict")
def post_predict(body: PredictIn, request: Request) -> PredictOut:
    """Run the model now on feature rows the caller sends (online inference)."""
    model = request.app.state.model
    try:
        x = to_model_input(model, pd.DataFrame(body.rows))
        pred = model.predict(x)  # MLflow checks the signature first
    except (ValueError, MlflowException) as e:  # missing column or wrong type: the caller's mistake
        raise HTTPException(status_code=422, detail=str(e)[:300]) from e
    return PredictOut(forecasts=np.asarray(pred, dtype=float).tolist())
