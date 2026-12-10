"""Raw Kaggle files, their parquet copies, and a DuckDB connection over them."""

from pathlib import Path

import duckdb

RAW_DIR = Path("data/raw")  # the CSVs from Kaggle (relative to the repo root)
INTERIM_DIR = Path("data/interim")  # parquet copies made by csv_to_parquet()
EXPECTED_FILES = (
    "sales_train.csv",
    "sales_test.csv",
    "inventory.csv",
    "calendar.csv",
    "test_weights.csv",
    "solution.csv",
)
TABLES = ("sales_train", "sales_test", "inventory", "calendar", "test_weights")


def missing_raw_files(raw_dir: Path = RAW_DIR) -> list[str]:
    """Return the expected CSV files that are not in raw_dir (an empty list means all present)."""
    return [name for name in EXPECTED_FILES if not (raw_dir / name).is_file()]


def csv_to_parquet(raw_dir: Path = RAW_DIR, out_dir: Path = INTERIM_DIR) -> list[Path]:
    """Convert each raw CSV to parquet once; sales tables are sorted by series and date."""
    out_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()  # in-memory: DuckDB only streams from CSV to parquet
    written = []
    for name in TABLES:
        order = "order by unique_id, date" if name.startswith("sales") else ""
        target = out_dir / f"{name}.parquet"
        con.sql(
            f"copy (select * from read_csv('{raw_dir / name}.csv') {order}) "
            f"to '{target}' (format parquet)"
        )
        written.append(target)
    return written


def connect(data_dir: Path = INTERIM_DIR) -> duckdb.DuckDBPyConnection:
    """In-memory DuckDB with one view per parquet table, e.g. `select * from sales_train`."""
    con = duckdb.connect()
    for name in TABLES:
        con.sql(f"create view {name} as select * from read_parquet('{data_dir / name}.parquet')")
    return con
