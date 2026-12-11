import datetime as dt

import numpy as np
import pandas as pd
import pytest

from retail_demand_forecasting.backtest import (
    category_mean,
    evaluate,
    growth_bucket,
    rolling_origins,
    same_weekday_mean,
    seasonal_naive,
)

ORIGIN = pd.Timestamp("2024-05-05")


def toy_rows() -> pd.DataFrame:
    """4 series at one origin, one target day each. Series 3 has no history of its own
    (like a product that comes back after months); series 4 is alone in its category."""
    return pd.DataFrame(
        {
            "origin": [ORIGIN] * 4,
            "unique_id": [1, 2, 3, 4],
            "warehouse": ["Prague_1"] * 4,
            "category_l3": ["Milk", "Milk", "Milk", "Cheese"],
            "sales_same_weekday": [10.0, np.nan, np.nan, np.nan],
            "mean_same_weekday_4": [12.0, 30.0, np.nan, np.nan],
            "mean_28_in_stock": [11.0, 31.0, np.nan, np.nan],
            "target_sales": [10.0, 20.0, 30.0, 5.0],
            "weight": [1.0, 1.0, 2.0, 1.0],
        }
    )


def test_rolling_origins_are_weekly_and_end_at_last() -> None:
    got = rolling_origins(dt.date(2024, 5, 5), n=3)
    assert got == [dt.date(2024, 4, 21), dt.date(2024, 4, 28), dt.date(2024, 5, 5)]


def test_category_mean_fills_series_without_history() -> None:
    # Milk: mean of 11 and 31 = 21 (series 3 has no value and is skipped); Cheese: nothing -> 0
    assert category_mean(toy_rows()).tolist() == [21.0, 21.0, 21.0, 0.0]


def test_fallback_chains_only_fill_gaps() -> None:
    rows = toy_rows()
    assert seasonal_naive(rows).tolist() == [10.0, 21.0, 21.0, 0.0]
    assert same_weekday_mean(rows).tolist() == [12.0, 30.0, 21.0, 0.0]


def test_evaluate_overall_and_by_group() -> None:
    rows = toy_rows()
    pred = pd.Series([10.0, 10.0, 10.0, 5.0])  # errors 0, 10, 20, 0
    overall = evaluate(rows, pred)
    assert overall.loc["all", "wmae"] == pytest.approx((0 + 10 + 2 * 20 + 0) / 5)
    by_cat = evaluate(rows, pred, by="category_l3")
    assert by_cat.loc["Cheese", "wmae"] == 0
    assert by_cat.loc["Milk", "rows"] == 3


def test_growth_bucket_edges_and_missing() -> None:
    rows = pd.DataFrame(
        {
            "mean_28_in_stock": [5.0, 8.0, 10.0, 13.0, 15.0, 4.0, 0.0, np.nan],
            "mean_364_in_stock": [10.0, 10.0, 10.0, 10.0, 10.0, 0.0, 0.0, 10.0],
        }
    )
    # ratios 0.5, 0.8, 1.0, 1.3, 1.5, 4/0 = inf, 0/0 = NaN, missing
    assert growth_bucket(rows).tolist() == [
        "<0.8",
        "0.8-1.0",
        "1.0-1.25",
        "1.25-1.5",
        ">=1.5",
        ">=1.5",
        "unknown",
        "unknown",
    ]
