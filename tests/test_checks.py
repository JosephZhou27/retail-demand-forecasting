import duckdb
import pytest

from retail_demand_forecasting.checks import Check, load_checks, run_checks


def test_packaged_checks_parse() -> None:
    checks = load_checks()  # reads sql/checks.sql from inside the installed package
    names = [c.name for c in checks]
    assert len(names) == len(set(names))  # no duplicate names
    assert "duplicate_keys" in names
    assert all(c.sql.lower().startswith(("select", "with")) for c in checks)


def test_missing_header_is_an_error() -> None:
    with pytest.raises(ValueError, match="max_rows"):
        load_checks("-- name: broken\n-- why: no max_rows line\nselect 1;")


def test_duplicate_keys_check_finds_the_duplicate() -> None:
    con = duckdb.connect()  # a tiny in-memory database: no real data needed
    con.sql(
        "create table sales_train as select * from (values (1, date '2024-01-01'), "
        "(1, date '2024-01-01'), (1, date '2024-01-02')) t(unique_id, date)"
    )
    con.sql("create table sales_test as select * from sales_train where false")  # empty
    check = next(c for c in load_checks() if c.name == "duplicate_keys")
    [result] = run_checks(con, [check])
    assert result.n_rows == 1  # one (unique_id, date) pair appears twice
    assert not result.passed


def test_known_issue_fails_when_it_gets_worse() -> None:
    con = duckdb.connect()
    check = Check(name="toy", max_rows=1, why="toy", sql="select * from range(2)")  # 2 rows
    [result] = run_checks(con, [check])
    assert result.n_rows == 2 and not result.passed
