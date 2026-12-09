"""Where the raw Kaggle files live, and a check that they are all there."""

from pathlib import Path

RAW_DIR = Path("data/raw")  # relative to the repo root
EXPECTED_FILES = (
    "sales_train.csv",
    "sales_test.csv",
    "inventory.csv",
    "calendar.csv",
    "test_weights.csv",
    "solution.csv",
)


def missing_raw_files(raw_dir: Path = RAW_DIR) -> list[str]:
    """Return the expected CSV files that are not in raw_dir (an empty list means all present)."""
    return [name for name in EXPECTED_FILES if not (raw_dir / name).is_file()]
