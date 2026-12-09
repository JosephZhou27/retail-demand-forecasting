"""Run the SQL data checks in sql/checks.sql and report which ones fail."""

import re
from dataclasses import dataclass
from importlib.resources import files

import duckdb

from retail_demand_forecasting.data import connect


@dataclass(frozen=True)
class Check:
    name: str  # short id, e.g. "duplicate_keys"
    max_rows: int  # how many offending rows are acceptable
    why: str  # one line: what breaks if this check fails
    sql: str  # a query returning the offending rows


@dataclass(frozen=True)
class Result:
    check: Check
    n_rows: int  # offending rows found

    @property
    def passed(self) -> bool:
        return self.n_rows <= self.check.max_rows


def _header(key: str, block: str) -> str:
    """Return the value of a '-- key: value' line in a check block."""
    match = re.search(rf"^-- {key}: (.+)$", block, flags=re.MULTILINE)
    if match is None:
        raise ValueError(f"check is missing a '-- {key}:' line:\n{block[:200]}")
    return match.group(1).strip()


def load_checks(text: str | None = None) -> list[Check]:
    """Parse checks.sql: every check starts with '-- name:', '-- max_rows:' and '-- why:' lines."""
    if text is None:  # default: the file shipped inside the package
        text = (files("retail_demand_forecasting") / "sql" / "checks.sql").read_text()
    blocks = re.split(r"^(?=-- name: )", text, flags=re.MULTILINE)[1:]  # [0] is the file header
    checks = []
    for block in blocks:
        sql = "\n".join(line for line in block.splitlines() if not line.startswith("--"))
        checks.append(
            Check(
                name=_header("name", block),
                max_rows=int(_header("max_rows", block)),
                why=_header("why", block),
                sql=sql.strip().rstrip(";"),  # no trailing ';' so it can be wrapped in count(*)
            )
        )
    return checks


def run_checks(con: duckdb.DuckDBPyConnection, checks: list[Check]) -> list[Result]:
    """Count the offending rows of every check."""
    results = []
    for check in checks:
        (n_rows,) = con.sql(f"select count(*) from ({check.sql})").fetchall()[0]
        results.append(Result(check, int(n_rows)))
    return results


def main() -> int:
    """Print one line per check; exit code 1 if any check fails."""
    results = run_checks(connect(), load_checks())
    for r in results:
        status = "ok  " if r.passed else "FAIL"
        print(f"{status} {r.check.name:<25} {r.n_rows:>5} rows (max {r.check.max_rows:>4})")
    failed = [r.check.name for r in results if not r.passed]
    print(f"{len(results) - len(failed)}/{len(results)} checks passed")
    return 1 if failed else 0  # a non-zero exit code stops a pipeline or CI job


if __name__ == "__main__":
    raise SystemExit(main())
