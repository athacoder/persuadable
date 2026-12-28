from pathlib import Path

import duckdb

from persuadable.cli import main

RAW = Path(__file__).parent / "fixtures" / "raw"


def test_labels_command_writes_parquet(tmp_path, capsys):
    out = tmp_path / "feb.parquet"
    assert main(["labels", str(RAW), "2017-02", "--out", str(out)]) == 0
    assert "10 users in cohort, churn rate 0.400" in capsys.readouterr().out
    assert duckdb.execute(f"SELECT count(*) FROM '{out.as_posix()}'").fetchone()[0] == 10


def test_check_labels_command(capsys):
    assert main(["check-labels", str(RAW), "2017-02"]) == 0
    assert "agreement 0.9000" in capsys.readouterr().out
