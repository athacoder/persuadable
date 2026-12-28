"""Load the KKBox files into DuckDB views with parsed dates.

A data directory holds either the original CSVs or the Parquet files written by
`persuadable convert`; Parquet is used when present.
"""

from __future__ import annotations

from pathlib import Path

import duckdb

# Each table is the union of its original and _v2 file. The _v2 files overlap
# the originals, so transactions are de-duplicated.
SOURCES = {
    "transactions": ["transactions", "transactions_v2"],
    "members": ["members_v3"],
}
# The official label files are for different months, so they are kept apart.
OFFICIAL_LABELS = {"train": "2017-02", "train_v2": "2017-03"}


def connect(database: str = ":memory:", memory_limit: str = "12GB") -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(database)
    con.execute(f"SET memory_limit = '{memory_limit}'")
    return con


def _source(data_dir: Path, stem: str) -> str | None:
    parquet = data_dir / f"{stem}.parquet"
    if parquet.exists():
        return f"read_parquet('{parquet.as_posix()}')"
    csv = data_dir / f"{stem}.csv"
    if csv.exists():
        return f"read_csv('{csv.as_posix()}', header = true)"
    return None


def _union(data_dir: Path, stems: list[str]) -> str:
    parts = [s for s in (_source(data_dir, stem) for stem in stems) if s]
    if not parts:
        raise FileNotFoundError(f"none of {stems} found in {data_dir}")
    return " UNION ALL ".join(f"SELECT * FROM {p}" for p in parts)


def _ymd(col: str) -> str:
    return f"strptime(CAST({col} AS VARCHAR), '%Y%m%d')::DATE AS {col}"


def register(con: duckdb.DuckDBPyConnection, data_dir: str | Path) -> None:
    """Create the views `transactions`, plus `members` and `official_labels` if present."""
    data_dir = Path(data_dir)
    con.execute(
        f"""
        CREATE OR REPLACE VIEW transactions AS
        SELECT DISTINCT
            msno, payment_method_id, payment_plan_days, plan_list_price,
            actual_amount_paid, is_auto_renew,
            {_ymd("transaction_date")}, {_ymd("membership_expire_date")},
            is_cancel
        FROM ({_union(data_dir, SOURCES["transactions"])})
        """
    )
    if any(_source(data_dir, s) for s in SOURCES["members"]):
        con.execute(f"CREATE OR REPLACE VIEW members AS {_union(data_dir, SOURCES['members'])}")
    labels = [
        f"SELECT msno, is_churn, '{month}' AS month FROM {src}"
        for stem, month in OFFICIAL_LABELS.items()
        if (src := _source(data_dir, stem))
    ]
    if labels:
        con.execute(f"CREATE OR REPLACE VIEW official_labels AS {' UNION ALL '.join(labels)}")
