"""Experiment tracking: record every backtest in MLflow (params, scores, tags, files)."""

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd

from retail_demand_forecasting.backtest import evaluate

EXPERIMENT = "demand-forecast"  # one experiment = one project's folder of runs
LOCAL_TRACKING_URI = "sqlite:///mlflow.db"  # laptop: a sqlite file in the repo root


def setup(experiment: str = EXPERIMENT) -> str:
    """Choose where runs are stored, and which experiment they go into.
    At work, MLFLOW_TRACKING_URI holds the shared server's address; the code stays the same."""
    uri = os.environ.get("MLFLOW_TRACKING_URI", LOCAL_TRACKING_URI)
    mlflow.set_tracking_uri(uri)  # MLflow: where to store runs
    mlflow.set_experiment(experiment)  # MLflow: which experiment (created if missing)
    return uri


def git_commit() -> str:
    """Code version, e.g. "1739718"; "-dirty" is added when there are uncommitted changes."""
    try:
        out = subprocess.run(
            ["git", "describe", "--always", "--dirty"],  # short commit hash (+ "-dirty")
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):  # git missing, or not a repository
        return "unknown"
    return out.stdout.strip()


def backtest_metrics(rows: pd.DataFrame, pred: pd.Series) -> dict[str, float]:
    """The scores every run is compared on: WMAE, WAPE, bias, and WMAE per forecast week."""
    overall = evaluate(rows, pred).iloc[0]  # one row: wmae, wape, bias
    weekly = evaluate(rows, pred, by="week")["wmae"]  # rows "h 1-7" and "h 8-14"
    return {
        "wmae": float(overall["wmae"]),
        "wape": float(overall["wape"]),
        "bias": float(overall["bias"]),
        "wmae_week1": float(weekly["h 1-7"]),
        "wmae_week2": float(weekly["h 8-14"]),
    }


def log_backtest(
    params: dict[str, Any],
    metrics: dict[str, float],
    tags: dict[str, str],
    tables: dict[str, pd.DataFrame] | None = None,
    features: list[str] | None = None,
) -> None:
    """Write one backtest into the run opened by `with mlflow.start_run():`."""
    mlflow.log_params(params)  # MLflow: settings chosen before training
    mlflow.log_metrics(metrics)  # MLflow: scores measured after training
    mlflow.set_tags({"git_commit": git_commit(), **tags})  # MLflow: context for search
    with tempfile.TemporaryDirectory() as tmp:  # write files here, MLflow copies them
        for name, table in (tables or {}).items():
            path = Path(tmp) / f"{name}.csv"
            table.to_csv(path)
            mlflow.log_artifact(str(path), artifact_path="tables")  # MLflow: save a file
        if features is not None:
            path = Path(tmp) / "features.json"
            path.write_text(json.dumps(features, indent=1))
            mlflow.log_artifact(str(path))
