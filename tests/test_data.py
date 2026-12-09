from pathlib import Path

from retail_demand_forecasting.data import EXPECTED_FILES, missing_raw_files


def test_reports_every_file_when_folder_is_empty(tmp_path: Path) -> None:
    # tmp_path: pytest gives each test a fresh empty folder
    assert missing_raw_files(tmp_path) == list(EXPECTED_FILES)


def test_reports_nothing_when_all_files_exist(tmp_path: Path) -> None:
    for name in EXPECTED_FILES:
        (tmp_path / name).write_text("unique_id\n")  # a tiny fake CSV is enough
    assert missing_raw_files(tmp_path) == []
