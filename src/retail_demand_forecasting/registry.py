"""Model registry: package the forecaster, register versions, promote and load by alias.

Callers (batch job, API) only write `mlflow.pyfunc.load_model("models:/demand@champion")`
and get sales back; the sqrt target and the category handling stay inside the model."""

import tempfile
from importlib.metadata import version
from pathlib import Path
from typing import Any

import lightgbm as lgb
import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature
from mlflow.pyfunc.model import PythonModel, PythonModelContext

import retail_demand_forecasting
from retail_demand_forecasting.model import Mode, feature_columns, predict

MODEL_NAME = "demand"  # the registered model's name
CHAMPION, CHALLENGER = "champion", "challenger"  # aliases: in use / candidate


class DemandModel(PythonModel):
    """The packaged model. MLflow calls load_context() once when loading, predict() on every
    call. predict() reuses model.predict(): select columns, categories, predict, square, clip."""

    def __init__(self, mode: Mode) -> None:
        self.mode = mode

    def load_context(self, context: PythonModelContext) -> None:
        self.booster = lgb.Booster(model_file=context.artifacts["booster"])  # read the file back

    def predict(self, context: Any, model_input: pd.DataFrame, params: Any = None) -> pd.Series:
        return predict(self.booster, model_input, self.mode)  # sales, not sqrt(sales)


def serving_input(rows: pd.DataFrame, mode: Mode) -> pd.DataFrame:
    """Rows in the agreed form: feature columns only, text as str, numbers as float64."""
    x = rows[feature_columns(mode)].copy()
    for col in x.columns:
        is_number = pd.api.types.is_numeric_dtype(x[col])
        x[col] = x[col].astype("float64" if is_number else "str")
    return x


def log_demand_model(booster: lgb.Booster, mode: Mode, example_rows: pd.DataFrame) -> str:
    """Save the packaged model into the active run; returns its URI for registering."""
    example = serving_input(example_rows.head(5), mode)  # 5 rows as an example input
    signature = infer_signature(example, predict(booster, example, mode))  # input/output types
    with tempfile.TemporaryDirectory() as tmp:
        booster_file = str(Path(tmp) / "booster.txt")
        booster.save_model(booster_file)  # LightGBM: save the trees as a text file
        info = mlflow.pyfunc.log_model(  # MLflow: save the packaged model
            name="model",  # folder name inside the run
            python_model=DemandModel(mode),  # our wrapper class
            artifacts={"booster": booster_file},  # files the wrapper needs
            code_paths=[str(Path(retail_demand_forecasting.__file__).parent)],  # our package
            signature=signature,  # the contract: column names and types
            input_example=example,  # an example colleagues can copy
            pip_requirements=[  # library versions to install where it's loaded
                f"{p}=={version(p)}" for p in ("lightgbm", "pandas", "numpy", "duckdb")
            ],
        )
    return str(info.model_uri)


def register(model_uri: str, description: str) -> str:
    """Add the model as the next version of "demand", with a note; returns the version."""
    mv = mlflow.register_model(model_uri, MODEL_NAME)  # MLflow: new version 1, 2, 3...
    MlflowClient().update_model_version(MODEL_NAME, mv.version, description=description)
    return str(mv.version)


def run_of(version_: str) -> Any:
    """The run a model version came from: its params, metrics and tags."""
    client = MlflowClient()
    run_id = client.get_model_version(MODEL_NAME, version_).run_id
    return client.get_run(str(run_id))


def promote_if_better(version_: str, metric: str = "wmae") -> bool:
    """Promotion rule: the new version becomes challenger; it takes champion only if its
    metric is lower on the same validation window (or if there is no champion yet)."""
    client = MlflowClient()
    client.set_registered_model_alias(MODEL_NAME, CHALLENGER, version_)  # MLflow: set alias
    aliases = client.get_registered_model(MODEL_NAME).aliases  # e.g. {"champion": "1"}
    if CHAMPION in aliases:
        new, old = run_of(version_), run_of(aliases[CHAMPION])
        if new.data.tags["validation"] != old.data.tags["validation"]:
            raise ValueError("different validation windows: scores can't be compared")
        if new.data.metrics[metric] >= old.data.metrics[metric]:
            return False  # not better: champion stays
    client.set_registered_model_alias(MODEL_NAME, CHAMPION, version_)
    return True
