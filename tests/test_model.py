import datetime as dt

import numpy as np
import pandas as pd
import pytest
from test_features import EARLY, LATE, features, toy_database

from retail_demand_forecasting.backtest import backtest_rows
from retail_demand_forecasting.features import COMPETITION_FEATURES, LABELS
from retail_demand_forecasting.model import (
    feature_columns,
    fit,
    predict,
    submission,
    training_rows,
    training_table,
)


def test_production_mode_has_no_target_day_orders() -> None:
    assert not set(COMPETITION_FEATURES) & set(feature_columns("production"))
    assert set(COMPETITION_FEATURES) <= set(feature_columns("competition"))
    assert not set(LABELS) & set(feature_columns("competition"))


def test_only_competition_features_see_future_orders() -> None:
    """Scramble total_orders after the origin: production-mode inputs must not move."""
    clean = features(toy_database(scramble_future=False))
    con = toy_database(scramble_future=False)
    con.sql(f"update sales_train set total_orders = random() * 1e5 where date > date '{EARLY}'")
    scrambled = features(con)
    for col in feature_columns("production"):
        pd.testing.assert_series_equal(clean[col], scrambled[col], obj=col)
    assert not clean["orders_target"].equals(scrambled["orders_target"])  # the scramble worked


def test_training_rows_only_have_known_labels() -> None:
    rows = pd.DataFrame({"date": pd.to_datetime(["2024-05-04", "2024-05-05", "2024-05-06"])})
    assert len(training_rows(rows, dt.date(2024, 5, 5))) == 2


def toy_model_rows(n: int) -> pd.DataFrame:
    """Random numbers in every model column: enough to check that fit and predict run."""
    rng = np.random.default_rng(0)
    cols = feature_columns("competition")
    rows = pd.DataFrame(rng.uniform(0, 10, (n, len(cols))), columns=cols)
    for col in ["warehouse", "category_l1", "category_l2", "category_l3", "category_l4"]:
        rows[col] = rng.choice(["a", "b", "c"], n)
    rows["common_name"] = rng.choice(["Milk", "Bread"], n)
    rows["name"] = rows["common_name"] + "_" + rng.choice(["1", "2"], n)
    rows["target_sales"] = rows["mean_14"] * 3 + rng.uniform(0, 1, n)
    return rows


def test_fit_and_predict_give_non_negative_sales() -> None:
    rows = toy_model_rows(300)
    model = fit(rows, "competition", num_rounds=20, params={"min_data_in_leaf": 5})
    pred = predict(model, rows, "competition")
    assert len(pred) == len(rows)
    assert (pred >= 0).all()
    assert np.corrcoef(pred, rows["target_sales"])[0, 1] > 0.9  # it learned mean_14 * 3


def test_submission_format() -> None:
    rows = pd.DataFrame(
        {"unique_id": [1226, 7], "date": pd.to_datetime(["2024-06-03", "2024-06-16"])}
    )
    sub = submission(rows, pd.Series([1.5, 0.0]))
    assert sub["id"].tolist() == ["1226_2024-06-03", "7_2024-06-16"]
    assert list(sub.columns) == ["id", "sales_hat"]
    assert sub["sales_hat"].tolist() == pytest.approx([1.5, 0.0])


def test_training_table_matches_backtest_rows() -> None:
    """Built in pieces and slimmed, but the same rows and (almost) the same values."""
    con = toy_database(scramble_future=False)
    con.sql("create table test_weights as select unnest([1, 2]) as unique_id, 1.0 as weight")
    whole = backtest_rows(con, [EARLY, LATE])
    pieces = training_table(con, [EARLY, LATE], chunk_size=1)  # one origin per piece
    assert len(pieces) == len(whole)
    assert pieces["mean_28_in_stock"].dtype == "float32"
    assert isinstance(pieces["name"].dtype, pd.CategoricalDtype)
    np.testing.assert_allclose(pieces["target_sales"], whole["target_sales"], rtol=1e-6)
