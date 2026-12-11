"""Batch safety rules: checks catch bad numbers, reruns replace, failures change nothing."""

import datetime as dt
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from retail_demand_forecasting.batch import check, write

AS_OF = dt.date(2024, 6, 2)


def toy_forecasts(as_of: dt.date = AS_OF, n_products: int = 2) -> pd.DataFrame:
    """14 days for each of a few products, shaped like the `forecasts` table."""
    days = pd.date_range(as_of + dt.timedelta(days=1), periods=14)
    return pd.DataFrame(
        [
            {"as_of": as_of, "unique_id": uid, "warehouse": "Brno_1", "name": "Milk_1",
             "date": day, "h": h, "forecast": 10.0, "model_version": "2",
             "created_at": dt.datetime(2026, 12, 11)}
            for uid in range(n_products)
            for h, day in enumerate(days, start=1)
        ]
    )  # fmt: skip


def count_rows(db: Path) -> int:
    with duckdb.connect(db, read_only=True) as con:
        return int(con.sql("select count(*) from forecasts").fetchall()[0][0])


def test_check_finds_bad_forecasts() -> None:
    assert check(toy_forecasts()) == []  # good rows: no problems
    bad = toy_forecasts().assign(forecast=-1.0)
    assert check(bad) == ["28 negative forecasts"]


def test_rerun_replaces_rows_instead_of_adding(tmp_path: Path) -> None:
    db = tmp_path / "f.duckdb"
    write(toy_forecasts(), AS_OF, db)
    write(toy_forecasts(), AS_OF, db)  # same as_of again: replaces
    assert count_rows(db) == 28
    write(toy_forecasts(AS_OF + dt.timedelta(days=7)), AS_OF + dt.timedelta(days=7), db)
    assert count_rows(db) == 56  # a new week is added next to the old one


def test_failed_write_keeps_the_old_rows(tmp_path: Path) -> None:
    db = tmp_path / "f.duckdb"
    write(toy_forecasts(), AS_OF, db)
    broken = pd.concat([toy_forecasts(), toy_forecasts()])  # every row twice
    with pytest.raises(duckdb.ConstraintException):  # the primary key refuses duplicates
        write(broken, AS_OF, db)
    assert count_rows(db) == 28  # the delete was rolled back too
