import datetime as dt
from importlib.resources import files

import duckdb
import numpy as np
import pandas as pd
import pytest

from retail_demand_forecasting.features import LABELS, PAST_FEATURES, build_features

START = dt.date(2024, 1, 1)
EARLY = dt.date(2024, 2, 5)  # the origin we test
LATE = dt.date(2024, 2, 19)  # a second origin, so the data used reaches past EARLY
DISCOUNTS = [f"type_{k}_discount" for k in range(7)]


def toy_database(scramble_future: bool) -> duckdb.DuckDBPyConnection:
    """2 series x 70 days of fake data. With scramble_future=True, every value that is only
    known after EARLY (sales, availability, orders) is replaced by random junk."""
    rng = np.random.default_rng(0)
    days = pd.date_range(START, periods=70, freq="D")
    rows = []
    for uid in (1, 2):
        for day in days:
            rows.append(
                {
                    "unique_id": uid,
                    "date": day.date(),
                    "warehouse": "Prague_1",
                    "total_orders": 1000.0 + rng.integers(0, 50),
                    "sales": float(rng.integers(5, 50)),
                    "sell_price_main": 10.0 + (day.day % 3),  # planned prices: never scrambled
                    "availability": float(rng.choice([1.0, 1.0, 0.6])),
                    **{d: 0.0 for d in DISCOUNTS},
                }
            )
    train = pd.DataFrame(rows).drop([3, 10, 75])  # a few missing days, as in the real data
    if scramble_future:
        future = train["date"] > EARLY
        junk = np.random.default_rng(99)
        n = int(future.sum())
        train.loc[future, "sales"] = junk.uniform(0, 1e4, n)
        train.loc[future, "availability"] = junk.uniform(0.01, 1, n)
        train.loc[future, "total_orders"] = junk.uniform(0, 1e5, n)
    test = train.iloc[:0].drop(columns=["sales", "availability"])  # empty test table
    inventory = pd.DataFrame(
        {
            "unique_id": [1, 2],
            "product_unique_id": [1, 2],
            "name": ["a", "b"],
            "L1_category_name_en": ["Bakery"] * 2,
            "L2_category_name_en": ["B2"] * 2,
            "L3_category_name_en": ["B3"] * 2,
            "L4_category_name_en": ["B4"] * 2,
            "warehouse": ["Prague_1"] * 2,
        }
    )
    calendar = pd.DataFrame(
        {
            "date": [d.date() for d in days],
            "holiday_name": None,
            "holiday": 0,
            "shops_closed": 0,
            "winter_school_holidays": 0,
            "school_holidays": 0,
            "warehouse": "Prague_1",
        }
    )
    con = duckdb.connect()
    for name, frame in [
        ("sales_train", train),
        ("sales_test", test),
        ("inventory", inventory),
        ("calendar", calendar),
    ]:
        con.register(f"{name}_df", frame)  # make the pandas frame visible to SQL
        con.sql(f"create table {name} as select * from {name}_df")
    return con


def features(con: duckdb.DuckDBPyConnection, sql: str | None = None) -> pd.DataFrame:
    """Build features for two origins (as a backtest would) and keep the rows of EARLY."""
    keys = ["unique_id", "origin", "date"]
    f = build_features(con, [EARLY, LATE], sql).df()
    f = f[f["origin"] == pd.Timestamp(EARLY)]
    return f.sort_values(keys).reset_index(drop=True)


def test_targets_are_the_next_14_days() -> None:
    f = features(toy_database(scramble_future=False))
    assert f["h"].between(1, 14).all()
    assert (f["date"] > pd.Timestamp(EARLY)).all()


def test_past_features_ignore_the_future() -> None:
    clean = features(toy_database(scramble_future=False))
    scrambled = features(toy_database(scramble_future=True))
    # sanity: the scrambling really changed what happens after the origin
    assert not clean["target_sales"].equals(scrambled["target_sales"])
    # the test itself: no past feature may change when only the future changes
    for col in PAST_FEATURES:
        pd.testing.assert_series_equal(clean[col], scrambled[col], obj=col)


def test_leaky_sql_is_caught() -> None:
    """A rolling window that peeks one day ahead must make the leakage test fail."""
    sql = (files("retail_demand_forecasting") / "sql" / "features.sql").read_text()
    leaky = sql.replace(
        "rows between 6 preceding and current row", "rows between 6 preceding and 1 following"
    )
    assert leaky != sql
    clean = features(toy_database(scramble_future=False), leaky)
    scrambled = features(toy_database(scramble_future=True), leaky)
    with pytest.raises(AssertionError):
        pd.testing.assert_series_equal(clean["mean_7_in_stock"], scrambled["mean_7_in_stock"])


def test_labels_are_not_features() -> None:
    assert not set(LABELS) & set(PAST_FEATURES)
