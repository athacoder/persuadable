"""Everything the email trial says, written to one file that the website and README read."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import norm

from persuadable import effects as e
from persuadable.rules import RULES, in_order
from persuadable.trials import Trial
from persuadable.validity import group_sizes, guessable, imbalance

BUDGETS = [round(b, 2) for b in np.arange(0.05, 1.001, 0.05)]


def _effect(x: e.Effect) -> dict:
    return {"value": x.value, "se": x.se}


def customers_needed(gap: e.Effect, n: int, worth: float, power: float = 0.8) -> float:
    """Marked customers at which a true lead of this worth shows in 80% of trials (95% bar)."""
    return n * ((norm.ppf(0.975) + norm.ppf(power)) * gap.se / worth) ** 2


def write(trial: Trial, file: Path) -> dict:
    offers = range(1, len(trial.arms))
    out: dict = {
        "customers": len(trial),
        "arms": list(trial.arms),
        "valid": {
            "group sizes p": group_sizes(trial),
            "arms": {
                trial.arms[a]: {
                    "largest gap": max(imbalance(trial, a).values(), key=abs),
                    "guess": dict(zip(("auc", "p"), guessable(trial, a), strict=True)),
                }
                for a in offers
            },
        },
        "effects": [],
        "rules": {},
        "budgets": BUDGETS,
    }
    for outcome in trial.y:
        gains = e.scores(trial, outcome, e.expected(trial, outcome))
        for a in offers:
            plain = e.plain(trial, outcome, a)
            sd = float(trial.y[outcome].std())
            counts = np.bincount(trial.arm)
            out["effects"].append(
                {
                    "outcome": outcome,
                    "arm": trial.arms[a],
                    "none": float(trial.y[outcome][trial.arm == 0].mean()),
                    **_effect(plain),
                    "p": plain.p,
                    "bootstrap": e.bootstrap(trial, outcome, a),
                    "adjusted": _effect(e.adjusted(gains, a)),
                    "smallest visible": e.smallest_visible(sd, counts[a], counts[0]),
                }
            )
    for row, p in zip(out["effects"], e.holm([r["p"] for r in out["effects"]]), strict=True):
        row["p corrected"] = p

    for outcome in trial.y:
        ordered = in_order(trial, outcome)
        rows = {}
        for r in RULES:
            rows[r] = {
                "curve": [_effect(ordered.value(r, b)) for b in BUDGETS],
                "over random at 30%": _effect(ordered.over_random(r, 0.3)),
                "qini": _effect(ordered.qini(r)),
                "first offer share": float((ordered.arms[r] == 1).mean()),
            }
            if r != "buyers":
                gap = ordered.gap(r, "buyers", 0.3)
                rows[r]["lead"] = [_effect(ordered.gap(r, "buyers", b)) for b in BUDGETS]
                rows[r]["lead at 30%"] = _effect(gap)
                # A tenth of what the better offer earns when 30% are picked by lot.
                worth = (
                    0.1 * 0.3 * max(x["value"] for x in out["effects"] if x["outcome"] == outcome)
                )
                rows[r]["customers needed"] = customers_needed(gap, len(ordered.gains), worth)
        out["rules"][outcome] = rows
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(out, indent=1))
    return out


def text(r: dict) -> str:
    lines = [f"{r['customers']:,} customers. Group sizes: p = {r['valid']['group sizes p']:.2f}"]
    for arm, v in r["valid"]["arms"].items():
        lines.append(f"  {arm}: a model guesses the group with AUC {v['guess']['auc']:.3f}")
    for row in r["effects"]:
        lines.append(
            f"{row['outcome']:10} {row['arm']:14} {row['value']:+.4f} "
            f"(95% within {1.96 * row['se']:.4f}), corrected p = {row['p corrected']:.2g}"
        )
    for outcome, rows in r["rules"].items():
        lines.append(f"Offer to 30%, {outcome}: gain over picking by lot, in error bars")
        for name, row in rows.items():
            gap = row["over random at 30%"]
            lead = row.get("lead at 30%")
            lines.append(
                f"  {RULES[name]:30} {gap['value'] / gap['se']:+.1f}"
                + (f"   against likely buyers {lead['value'] / lead['se']:+.1f}" if lead else "")
                + (f"   needs {row['customers needed']:,.0f} customers" if lead else "")
            )
    return "\n".join(lines)
