"""Build the point-in-time feature table from sql/features.sql."""

import datetime as dt
from importlib.resources import files

import duckdb

CATEGORICAL_FEATURES = (  # product and warehouse identity; LightGBM splits on groups of values
    "warehouse",
    "category_l1",
    "category_l2",
    "category_l3",
    "category_l4",
    "common_name",
    "name",
)
PAST_FEATURES = (  # computed only from rows dated on or before the origin
    "mean_7_in_stock",
    "mean_28_in_stock",
    "days_listed_28",
    "availability_28",
    "days_since_last_sale",
    "sales_same_weekday",
    "mean_same_weekday_4",
    "orders_mean_7",
    "mean_14",
    "order_share_28",
    "mean_91_in_stock",
    "mean_364_in_stock",
)
KNOWN_AHEAD_FEATURES = (  # planned in advance, taken from the target day
    "weekday",
    "holiday",
    "shops_closed",
    "school_holidays",
    "winter_school_holidays",
    "holiday_tomorrow",
    "holiday_yesterday",
    "day_of_year_sin",
    "day_of_year_cos",
    "days_since_2020",
    "price",
    "discount",
    "relative_price",
    "price_vs_364",
    *(f"type_{k}_discount" for k in range(7)),
    "max_discount_0_5",
    "name_products",
    "name_discount_mean",
    "price_vs_l3",
)
COMPETITION_FEATURES = (  # built from the target day's total_orders: Kaggle gives them, reality not
    "orders_target",
    "orders_ratio",
    "share_x_orders",
    "same_weekday_x_ratio",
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
