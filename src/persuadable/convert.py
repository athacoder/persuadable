"""Convert the downloaded KKBox CSVs to Parquet once, so later steps read them fast.

The listening logs are about 30 GB as CSV, so they are written partitioned by
month and never loaded into memory whole.
"""

from __future__ import annotations

from pathlib import Path

import duckdb

PLAIN = ["transactions", "transactions_v2", "members_v3", "train", "train_v2"]
LOGS = ["user_logs", "user_logs_v2"]


def convert(con: duckdb.DuckDBPyConnection, raw_dir: str | Path, out_dir: str | Path) -> list[str]:
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for stem in PLAIN:
        src = raw_dir / f"{stem}.csv"
        if src.exists():
            dst = out_dir / f"{stem}.parquet"
            con.execute(
                f"COPY (SELECT * FROM read_csv('{src.as_posix()}', header = true)) "
                f"TO '{dst.as_posix()}' (FORMAT parquet)"
            )
            written.append(dst.name)
    for stem in LOGS:
        src = raw_dir / f"{stem}.csv"
        if src.exists():
            dst = out_dir / stem
            con.execute(
                f"COPY (SELECT *, date // 100 AS month "
                f"FROM read_csv('{src.as_posix()}', header = true)) "
                f"TO '{dst.as_posix()}' (FORMAT parquet, PARTITION_BY (month), OVERWRITE)"
            )
            written.append(f"{dst.name}/")
    return written
