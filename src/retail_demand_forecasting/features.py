"""Build the point-in-time feature table from sql/features.sql."""

import datetime as dt
from importlib.resources import files

import duckdb

PAST_FEATURES = (  # computed only from rows dated on or before the origin
    "mean_7_in_stock",
    "mean_28_in_stock",
    "days_listed_28",
    "availability_28",
    "days_since_last_sale",
    "sales_same_weekday",
    "mean_same_weekday_4",
    "orders_mean_7",
)
KNOWN_AHEAD_FEATURES = (  # planned in advance, taken from the target day
    "weekday",
    "holiday",
    "shops_closed",
    "school_holidays",
    "winter_school_holidays",
    "price",
    "discount",
    "relative_price",
)
LABELS = ("target_sales", "target_availability")  # never use as model inputs


def build_features(
    con: duckdb.DuckDBPyConnection, origins: list[dt.date], sql: str | None = None
) -> duckdb.DuckDBPyRelation:
    """Feature rows for every listed (series, day) within 14 days after each origin.

    `sql` replaces the packaged features.sql; only tests use it.
    """
    con.sql("create or replace temp table origins (origin date)")
    con.executemany("insert into origins values (?)", [[o] for o in origins])
    if sql is None:
        sql = (files("retail_demand_forecasting") / "sql" / "features.sql").read_text()
    return con.sql(sql)
