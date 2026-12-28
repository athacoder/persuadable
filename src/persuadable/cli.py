"""Command line: persuadable report, study and site; convert, labels and check-labels are older."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from persuadable import criteo, data, report, site, study
from persuadable.convert import convert
from persuadable.labels import compare_official, store_labels
from persuadable.trials import hillstrom


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="persuadable")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("report", help="check the email trial and compare targeting rules on it")
    p.add_argument("csv")
    p.add_argument("--out", default="results")

    p = sub.add_parser("study", help="how often small trials pick the wrong rule (about an hour)")
    p.add_argument("csv")
    p.add_argument("--out", default="results")

    p = sub.add_parser("criteo", help="the same study on Criteo's 14 million people (hours)")
    p.add_argument("csv")
    p.add_argument("--ready", default="data/criteo", help="where the prepared arrays go")
    p.add_argument("--out", default="results")

    p = sub.add_parser("site", help="collect the results for the website")
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="web/public/data.json")

    p = sub.add_parser("convert", help="convert the KKBox CSVs to Parquet")
    p.add_argument("raw_dir")
    p.add_argument("out_dir")

    p = sub.add_parser("labels", help="write one month's cohort and churn labels")
    p.add_argument("data_dir")
    p.add_argument("month", help="YYYY-MM")
    p.add_argument("--out", help="Parquet file to write; prints a summary if omitted")

    p = sub.add_parser("check-labels", help="compare re-derived labels with the official ones")
    p.add_argument("data_dir")
    p.add_argument("month", choices=sorted(set(data.OFFICIAL_LABELS.values())))

    args = parser.parse_args(argv)
    if args.cmd == "site":
        site.write(Path(args.results), Path(args.out))
        return 0
    if args.cmd == "criteo":
        ready, out = Path(args.ready), Path(args.out)
        if not (ready / "audit.json").exists():
            criteo.prepare(Path(args.csv), ready)
        out.mkdir(parents=True, exist_ok=True)
        (out / "criteo-audit.json").write_text((ready / "audit.json").read_text())
        criteo.run(ready, out / "criteo")
        return 0
    if args.cmd in ("report", "study"):
        trial, out = hillstrom(args.csv), Path(args.out)
        if args.cmd == "study":
            study.run(trial, out / "study")
        else:
            print(report.text(report.write(trial, out / "email.json")))
        return 0

    con = data.connect()

    if args.cmd == "convert":
        for name in convert(con, args.raw_dir, args.out_dir):
            print(f"wrote {name}")
        return 0

    data.register(con, args.data_dir)

    if args.cmd == "labels":
        store_labels(con, args.month)
        if args.out:
            con.table("labels").write_parquet(args.out)
        n, churned = con.execute("SELECT count(*), sum(is_churn) FROM labels").fetchone()
        print(f"{args.month}: {n} users in cohort, churn rate {churned / n:.3f}" if n else "empty")
        return 0

    a = compare_official(con, args.month)
    print(
        f"{a.month}: ours {a.ours}, official {a.official}, shared {a.shared}, "
        f"agreement {a.rate:.4f}\n"
        f"  we say churn, official says stay: {a.ours_churn_official_stay}\n"
        f"  we say stay, official says churn: {a.ours_stay_official_churn}\n"
        f"  only in ours: {a.only_ours}, only in official: {a.only_official}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
