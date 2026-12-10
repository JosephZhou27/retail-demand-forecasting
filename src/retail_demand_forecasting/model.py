"""One global LightGBM for all series and all horizons h = 1..14 (the direct approach)."""

import datetime as dt
from typing import Any, Literal

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd

from retail_demand_forecasting.backtest import backtest_rows
from retail_demand_forecasting.features import (
    CATEGORICAL_FEATURES,
    COMPETITION_FEATURES,
    KNOWN_AHEAD_FEATURES,
    PAST_FEATURES,
)
from retail_demand_forecasting.metrics import wmae

Mode = Literal["production", "competition"]

PARAMS: dict[str, Any] = {
    "objective": "l2",  # squared error on sqrt(sales), see fit()
    "learning_rate": 0.05,
    "num_leaves": 255,
    "min_data_in_leaf": 50,
    "feature_fraction": 0.7,  # each tree sees a random 70% of the columns
    "lambda_l2": 1.0,
    "max_cat_to_onehot": 8,
    "cat_smooth": 20,
    "verbose": -1,
    "deterministic": True,  # same data + same params -> same model
    "force_row_wise": True,
    "seed": 0,
}


def weekly_origins(last: dt.date, weeks: int, days_before: tuple[int, ...] = (0,)) -> list[dt.date]:
    """Forecast origins for `weeks` weeks ending at `last` (a Sunday), oldest first.
    `days_before` adds origins inside each week: (0,) = Sundays only; (0, 4) = every Sunday
    and the Wednesday 4 days before it. More origins = more training rows from recent weeks."""
    return sorted(last - dt.timedelta(days=7 * w + d) for w in range(weeks) for d in days_before)


def category_levels(con: duckdb.DuckDBPyConnection) -> dict[str, list[str]]:
    """Every possible value of each categorical feature, taken from the inventory table.
    Fixed levels let tables built in pieces be stacked without turning back into text."""
    sql = {
        "warehouse": "warehouse",
        "category_l1": "L1_category_name_en",
        "category_l2": "L2_category_name_en",
        "category_l3": "L3_category_name_en",
        "category_l4": "L4_category_name_en",
        "name": "name",
        "common_name": "split_part(name, '_', 1)",
    }
    return {
        col: sorted(v for (v,) in con.sql(f"select distinct {expr} from inventory").fetchall() if v)
        for col, expr in sql.items()
    }


def training_table(
    con: duckdb.DuckDBPyConnection, origins: list[dt.date], chunk_size: int = 13
) -> pd.DataFrame:
    """backtest_rows() for many origins, built `chunk_size` origins at a time and slimmed:
    numbers as float32 (half of float64) and text as categories. Two years of weekly origins
    then take about 8 GB at peak instead of running out of memory."""
    levels = category_levels(con)
    parts = []
    for i in range(0, len(origins), chunk_size):
        part = backtest_rows(con, origins[i : i + chunk_size])
        for col in part.columns:
            if col in levels:
                part[col] = pd.Categorical(part[col], categories=levels[col])
            elif part[col].dtype == "float64":
                part[col] = part[col].astype("float32")
        parts.append(part)
    return pd.concat(parts, ignore_index=True)  # chunks are in origin order: still sorted


def feature_columns(mode: Mode) -> list[str]:
    """Model inputs. Production mode leaves out everything built from the target day's orders."""
    cols = [*CATEGORICAL_FEATURES, *PAST_FEATURES, *KNOWN_AHEAD_FEATURES, "h"]
    return cols + list(COMPETITION_FEATURES) if mode == "competition" else cols


def training_rows(rows: pd.DataFrame, origin: dt.date) -> pd.DataFrame:
    """Rows whose label was already known on `origin` (target day <= origin), the rule from 8.1."""
    return rows[rows["date"] <= pd.Timestamp(origin)]


def model_inputs(rows: pd.DataFrame, mode: Mode) -> pd.DataFrame:
    """The feature columns, text columns as pandas categories (LightGBM reads them natively)."""
    x = rows[feature_columns(mode)].copy()
    for col in CATEGORICAL_FEATURES:
        x[col] = x[col].astype("category")
    return x


def fit(
    train: pd.DataFrame,
    mode: Mode,
    num_rounds: int,
    valid: pd.DataFrame | None = None,
    params: dict[str, Any] | None = None,
) -> lgb.Booster:
    """Train on sqrt(sales). Squared error on the square root behaves much like absolute error on
    sales, and trains faster and steadier than the l1 objective (the 2nd and 3rd place trick).
    With `valid`, stop when the validation WMAE has not improved for 100 rounds."""
    params = {**PARAMS, **(params or {})}
    data = lgb.Dataset(model_inputs(train, mode), np.sqrt(train["target_sales"]))
    if valid is None:
        return lgb.train(params, data, num_boost_round=num_rounds)

    def valid_wmae(pred: np.ndarray, _: lgb.Dataset) -> tuple[str, float, bool]:
        y_hat = np.clip(pred, 0, None) ** 2  # back from the sqrt scale
        return "wmae", wmae(valid["target_sales"], y_hat, valid["weight"]), False  # lower = better

    valid_data = lgb.Dataset(
        model_inputs(valid, mode), np.sqrt(valid["target_sales"]), reference=data
    )
    return lgb.train(
        {**params, "metric": "None"},  # only our WMAE, not LightGBM's own l2
        data,
        num_boost_round=num_rounds,
        valid_sets=[valid_data],
        feval=valid_wmae,
        callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(200)],
    )


def predict(model: lgb.Booster, rows: pd.DataFrame, mode: Mode) -> pd.Series:
    """Forecast in units sold: square the sqrt-scale prediction, never below 0."""
    pred = np.asarray(model.predict(model_inputs(rows, mode)), dtype=float)
    return pd.Series(np.clip(pred, 0, None) ** 2, index=rows.index, name="sales_hat")


def submission(rows: pd.DataFrame, pred: pd.Series) -> pd.DataFrame:
    """Kaggle's format: id = "<unique_id>_<date>", sales_hat."""
    ids = rows["unique_id"].astype(str) + "_" + rows["date"].dt.strftime("%Y-%m-%d")
    return pd.DataFrame({"id": ids.to_numpy(), "sales_hat": pred.to_numpy()})
