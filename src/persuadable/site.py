"""Collect the results the website shows into one small file."""

from __future__ import annotations

import json
from pathlib import Path

from persuadable import criteo
from persuadable.rules import RULES
from persuadable.study import SIZES, false_alarms, summary

GAMES = 48  # stored trials per size that a visitor can judge


def real(folder: Path) -> tuple[list[dict], list[dict]]:
    """The study on real people, and the trials a visitor can judge (at the first budget)."""
    sizes, games = [], []
    for n in sorted(criteo.SIZES):
        rounds = criteo.results(folder, n)
        budgets = dict(zip(map(str, criteo.BUDGETS), map(criteo.summary, rounds), strict=True))
        sizes.append({"customers": n, "budgets": budgets})
        for r in rounds[0][:GAMES]:
            games.append(
                {
                    "customers": n,
                    "seen": {k: [round(v, 6) for v in r["value"][k]] for k in RULES},
                    "true": {k: round(r["true"][k], 6) for k in RULES},
                }
            )
    return sizes, games


def simulated(folder: Path) -> list[dict]:
    sizes = []
    for n in SIZES:
        rounds = {
            kind: json.loads((folder / f"{kind}-{n}.json").read_text())
            for kind in ("buyers", "persuadable", "alike")
        }
        row = {kind: summary(r) for kind, r in rounds.items()}
        sizes.append({"customers": n, **row, "false alarms": false_alarms(rounds["alike"])})
    return sizes


def write(results: Path, out: Path) -> None:
    sizes, games = real(results / "criteo")
    out.write_text(
        json.dumps(
            {
                "names": RULES,
                "games": games,
                "real": sizes,
                "groups": json.loads((results / "criteo-audit.json").read_text()),
                "sizes": simulated(results / "study"),
                "email": json.loads((results / "email.json").read_text()),
            }
        )
    )
