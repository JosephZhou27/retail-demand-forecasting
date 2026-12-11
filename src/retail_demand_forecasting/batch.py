"""Weekly batch job: load the champion, forecast the next 14 days, write the `forecasts` table.

Run at the repo root:  uv run forecast --as-of 2024-06-02
"""

import argparse
import datetime as dt
import logging
from pathlib import Path

import duckdb
import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.pyfunc import PyFuncModel
from mlflow.types import DataType

from retail_demand_forecasting.data import connect
from retail_demand_forecasting.features import build_features
from retail_demand_forecasting.registry import CHAMPION, MODEL_NAME
from retail_demand_forecasting.tracking import setup

log = logging.getLogger("forecast")  # messages go to the scheduler's log, not to print()
FORECASTS_DB = Path("data/forecasts.duckdb")  # local stand-in for the shared database
CREATE_TABLE = """
create table if not exists forecasts (
    as_of date,              -- last day with known sales when the forecast was made
    unique_id integer,       -- product in one warehouse
    warehouse varchar,
    name varchar,
    date date,               -- the day being forecast
    h integer,               -- days ahead, 1-14
    forecast double,         -- units expected to sell
    model_version varchar,   -- which registered version made it
    created_at timestamp,    -- when the job wrote it (UTC)
    primary key (as_of, unique_id, date)   -- the database itself refuses duplicates
)"""


def champion_version() -> str:
    """The version the `champion` alias points to right now, e.g. "2"."""
    return str(MlflowClient().get_model_version_by_alias(MODEL_NAME, CHAMPION).version)


def to_model_input(model: PyFuncModel, rows: pd.DataFrame) -> pd.DataFrame:
    """Rows in the form the model's signature asks for: its columns only, in its types."""
    columns = model.metadata.signature.inputs.inputs  # Day 9's contract: one (name, type) each
    missing = [c.name for c in columns if c.name not in rows.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    x = pd.DataFrame(index=rows.index)
    for c in columns:  # text as str; numbers as float64 (None becomes NaN, "abc" raises)
        x[c.name] = rows[c.name].astype("str" if c.type == DataType.string else "float64")
    return x


def make_forecasts(
    con: duckdb.DuckDBPyConnection, model: PyFuncModel, as_of: dt.date
) -> pd.DataFrame:
    """One row per listed product and day in the 14 days after `as_of`."""
    rows: pd.DataFrame = build_features(con, [as_of]).df()  # 7.4: features known on `as_of`
    pred = model.predict(to_model_input(model, rows))  # units sold (the wrapper squares back)
    return rows[["unique_id", "warehouse", "name", "date", "h"]].assign(forecast=np.asarray(pred))


def check(table: pd.DataFrame) -> list[str]:
    """Problems that must stop the job before anything is written; [] means all good."""
    problems = []
    if table.empty:
        problems.append("no rows")
    if table["forecast"].isna().any():
        problems.append(f"{table['forecast'].isna().sum()} empty forecasts")
    if (table["forecast"] < 0).any():
        problems.append(f"{(table['forecast'] < 0).sum()} negative forecasts")
    if table.duplicated(["unique_id", "date"]).any():
        problems.append("duplicate (product, day) rows")
    if not table["h"].between(1, 14).all():
        problems.append("days ahead outside 1-14")
    return problems


def write(table: pd.DataFrame, as_of: dt.date, db_path: Path) -> None:
    """Replace this as_of's rows in one transaction, so a rerun never leaves two copies."""
    with duckdb.connect(db_path) as con:  # creates the file if it doesn't exist
        con.execute(CREATE_TABLE)
        con.register("new_rows", table)  # lets SQL read the pandas DataFrame by this name
        con.begin()  # from here on: all or nothing
        try:
            con.execute("delete from forecasts where as_of = ?", [as_of])
            con.execute("insert into forecasts by name select * from new_rows")  # match by name
            con.commit()
        except Exception:
            con.rollback()  # undo the delete too: the old rows stay as they were
            raise


def main(argv: list[str] | None = None) -> int:
    """The `forecast` command. Exit code 0 = written, 1 = checks failed and nothing written."""
    parser = argparse.ArgumentParser(description="Write 14-day forecasts for one as-of date.")
    parser.add_argument(
        "--as-of",
        required=True,
        type=dt.date.fromisoformat,
        help="last day with known sales, YYYY-MM-DD",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=FORECASTS_DB,
        help=f"DuckDB file to write to (default {FORECASTS_DB})",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    setup()  # MLflow: local sqlite, or the server in MLFLOW_TRACKING_URI
    version = champion_version()  # resolve the alias once...
    model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}/{version}")  # ...and load that version
    table = make_forecasts(connect(), model, args.as_of).assign(
        as_of=args.as_of,
        model_version=version,
        created_at=dt.datetime.now(dt.UTC).replace(tzinfo=None),  # UTC, stored without zone
    )
    if problems := check(table):
        log.error("nothing written: %s", "; ".join(problems))
        return 1
    write(table, args.as_of, args.db)
    log.info(
        "wrote %d rows for as_of %s with model v%s to %s", len(table), args.as_of, version, args.db
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
