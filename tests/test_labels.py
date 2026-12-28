"""Churn label rules on hand-built users whose answers are known.

Feb 2017 cohort (cutoff 2017-02-01), one case per rule:
u01 renews 30 days after expiry -> stays      u02 renews 31 days after -> churns
u03 auto-renews before expiry -> stays        u04 never renews -> churns
u05 cancels, never renews -> churns           u06 cancels, then renews -> stays
u07 expires in March -> not in cohort         u08 lapsed in January -> not in cohort
u09 back-to-back plans, renews -> stays       u10 post-cutoff row doesn't extend -> churns
u11 renews on the cutoff day -> stays         u12 row duplicated across files -> stays
"""

from pathlib import Path

import pytest

from persuadable import data
from persuadable.convert import convert
from persuadable.labels import cohort_labels, compare_official, month_bounds

RAW = Path(__file__).parent / "fixtures" / "raw"

FEB_EXPECTED = {
    "u01": 0,
    "u02": 1,
    "u03": 0,
    "u04": 1,
    "u05": 1,
    "u06": 0,
    "u09": 0,
    "u10": 1,
    "u11": 0,
    "u12": 0,
}


@pytest.fixture
def con():
    c = data.connect()
    data.register(c, RAW)
    return c


def labels(con, month):
    return dict(cohort_labels(con, month).select("msno, is_churn").fetchall())


def test_feb_cohort_and_labels(con):
    assert labels(con, "2017-02") == FEB_EXPECTED


def test_march_cohort_follows_february_renewals(con):
    # Everyone whose known expiry moved into March; no March renewals in the fixture.
    assert labels(con, "2017-03") == {u: 1 for u in ["u03", "u06", "u07", "u09", "u11", "u12"]}


def test_duplicate_rows_across_files_are_removed(con):
    n = con.execute("SELECT count(*) FROM transactions WHERE msno = 'u12'").fetchone()[0]
    assert n == 2


def test_dates_are_parsed(con):
    t = con.execute("SELECT typeof(transaction_date) FROM transactions LIMIT 1").fetchone()[0]
    assert t == "DATE"


def test_agreement_with_official_labels(con):
    a = compare_official(con, "2017-02")
    # u10 is labelled "stay" in the fixture's official file on purpose; u99 is official-only.
    assert (a.ours, a.official, a.shared, a.agree) == (10, 11, 10, 9)
    assert (a.ours_churn_official_stay, a.ours_stay_official_churn) == (1, 0)
    assert (a.only_ours, a.only_official) == (0, 1)
    assert a.rate == pytest.approx(0.9)


def test_month_bounds_wraps_the_year():
    assert [d.isoformat() for d in month_bounds("2016-12")] == ["2016-12-01", "2017-01-01"]


def test_parquet_gives_same_labels(tmp_path):
    written = convert(data.connect(), RAW, tmp_path)
    assert "user_logs/" in written
    assert (tmp_path / "user_logs" / "month=201701").is_dir()
    c = data.connect()
    data.register(c, tmp_path)
    assert labels(c, "2017-02") == FEB_EXPECTED
