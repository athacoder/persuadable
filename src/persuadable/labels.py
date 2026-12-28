"""Monthly churn cohorts, and agreement with the official challenge labels."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from importlib import resources

import duckdb

LABELS_SQL = resources.files("persuadable").joinpath("sql/labels.sql").read_text()


def month_bounds(month: str) -> tuple[dt.date, dt.date]:
    """'2017-02' -> (2017-02-01, 2017-03-01)."""
    start = dt.date.fromisoformat(f"{month}-01")
    nxt = dt.date(start.year + start.month // 12, start.month % 12 + 1, 1)
    return start, nxt


def cohort_labels(con: duckdb.DuckDBPyConnection, month: str) -> duckdb.DuckDBPyRelation:
    cutoff, next_month = month_bounds(month)
    return con.sql(LABELS_SQL, params={"cutoff": cutoff, "next_month": next_month})


def store_labels(con: duckdb.DuckDBPyConnection, month: str, table: str = "labels") -> None:
    """Compute one month's labels once into a temp table, for repeated queries."""
    cutoff, next_month = month_bounds(month)
    con.execute(
        f"CREATE OR REPLACE TEMP TABLE {table} AS {LABELS_SQL}",
        {"cutoff": cutoff, "next_month": next_month},
    )


@dataclass(frozen=True)
class Agreement:
    month: str
    ours: int
    official: int
    shared: int
    agree: int
    ours_churn_official_stay: int
    ours_stay_official_churn: int
    only_ours: int
    only_official: int

    @property
    def rate(self) -> float:
        return self.agree / self.shared if self.shared else float("nan")


def compare_official(con: duckdb.DuckDBPyConnection, month: str) -> Agreement:
    """Compare re-derived labels with `official_labels` for the same month."""
    store_labels(con, month, "ours")
    row = con.execute(
        """
        WITH o AS (SELECT msno, is_churn FROM official_labels WHERE month = $month)
        SELECT
            count(ours.msno),
            count(o.msno),
            count(ours.msno) FILTER (WHERE o.msno IS NOT NULL),
            count(*) FILTER (WHERE ours.is_churn = o.is_churn),
            count(*) FILTER (WHERE ours.is_churn = 1 AND o.is_churn = 0),
            count(*) FILTER (WHERE ours.is_churn = 0 AND o.is_churn = 1),
            count(*) FILTER (WHERE o.msno IS NULL),
            count(*) FILTER (WHERE ours.msno IS NULL)
        FROM ours FULL OUTER JOIN o ON ours.msno = o.msno
        """,
        {"month": month},
    ).fetchone()
    assert row is not None
    return Agreement(month, *row)
