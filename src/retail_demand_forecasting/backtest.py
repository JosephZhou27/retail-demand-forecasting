"""Rolling-origin backtest: origins, baseline forecasters and grouped metrics."""

import datetime as dt
from collections.abc import Callable, Sequence

import duckdb
import numpy as np
import pandas as pd

from retail_demand_forecasting.features import build_features
from retail_demand_forecasting.metrics import bias, wape, wmae

# A forecaster takes feature rows (one per series x origin x target day) and returns
# one prediction per row, using only the feature columns, never the labels.
Forecaster = Callable[[pd.DataFrame], pd.Series]


def rolling_origins(last: dt.date, n: int, step_days: int = 7) -> list[dt.date]:
    """n forecast origins, step_days apart, ending at `last`, oldest first."""
    return [last - dt.timedelta(days=step_days * k) for k in reversed(range(n))]


def backtest_rows(con: duckdb.DuckDBPyConnection, origins: Sequence[dt.date]) -> pd.DataFrame:
    """Feature rows for the origins that have a known label, with each series' metric weight."""
    rows: pd.DataFrame = build_features(con, list(origins)).df()
    weights = con.sql("select unique_id, weight from test_weights").df()
    rows = rows.merge(weights, on="unique_id", how="inner")  # every series has a weight
    rows = rows[rows["target_sales"].notna()]  # test days have no label: nothing to score
    rows["week"] = (rows["h"] > 7).map({False: "h 1-7", True: "h 8-14"})
    # SQL returns rows in no guaranteed order; sort so every run feeds models identical input
    return rows.sort_values(["origin", "unique_id", "date"], ignore_index=True)


def category_mean(rows: pd.DataFrame) -> pd.Series:
    """Average in-stock sales of the other series in the same warehouse x L3 category, as of
    the origin. Used for series with no recent history of their own (new or long unlisted)."""
    per_series = rows.drop_duplicates(["origin", "unique_id"])  # count each series once per origin
    keys = ["origin", "warehouse", "category_l3"]
    means = per_series.groupby(keys)["mean_28_in_stock"].mean().rename("category_mean")
    return rows.join(means, on=keys)["category_mean"].fillna(0.0)  # empty category -> 0


def seasonal_naive(rows: pd.DataFrame) -> pd.Series:
    """Sales on the same weekday in the last week before the origin."""
    return rows["sales_same_weekday"].fillna(category_mean(rows))


def same_weekday_mean(rows: pd.DataFrame) -> pd.Series:
    """In-stock mean of the last 4 same weekdays, then the 28-day in-stock mean, then the
    category mean: each step only fills rows that the step before left empty."""
    return rows["mean_same_weekday_4"].fillna(rows["mean_28_in_stock"]).fillna(category_mean(rows))


BASELINES: dict[str, Forecaster] = {
    "seasonal_naive": seasonal_naive,
    "same_weekday_mean": same_weekday_mean,
    "category_mean": category_mean,
}


GROWTH_EDGES = (0.8, 1.0, 1.25, 1.5)
GROWTH_LABELS = ("<0.8", "0.8-1.0", "1.0-1.25", "1.25-1.5", ">=1.5")


def growth_bucket(rows: pd.DataFrame) -> pd.Series:
    """Each row's series growth as of the origin: 28-day in-stock mean / 364-day in-stock mean,
    cut at GROWTH_EDGES (each bucket includes its lower edge); "unknown" when the ratio can't be
    computed. Group evaluate() by it to check whether growing series are under-forecast."""
    ratio = (rows["mean_28_in_stock"] / rows["mean_364_in_stock"]).astype("float64")  # x/0 -> inf
    position = np.digitize(ratio, GROWTH_EDGES)  # 0 below 0.8 ... 4 at 1.5 and above (inf too)
    labels = pd.Series(np.array(GROWTH_LABELS)[position], index=rows.index)
    return labels.where(ratio.notna(), "unknown")  # 0/0 or a missing mean -> unknown


def evaluate(
    rows: pd.DataFrame, pred: pd.Series, by: str | list[str] | None = None
) -> pd.DataFrame:
    """WMAE, WAPE and bias of `pred` against target_sales, overall or per group."""

    def scores(g: pd.DataFrame) -> pd.Series:
        y, p = g["target_sales"], pred.loc[g.index]
        return pd.Series(
            {
                "rows": len(g),
                "wmae": wmae(y, p, g["weight"]),
                "wape": wape(y, p),
                "bias": bias(y, p),
            }
        )

    if by is None:
        return scores(rows).to_frame("all").T
    return pd.DataFrame(rows.groupby(by).apply(scores))  # one row per group
