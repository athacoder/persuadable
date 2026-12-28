"""How often does a trial pick the wrong rule, and how much too good is the number it reports?

One round: run a trial of n customers, let every rule compete in it, pick a rule, then look up
what each rule is truly worth."""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from scipy.stats import norm

from persuadable.effects import Effect
from persuadable.rules import RULES, crossfit, in_order, learn, place
from persuadable.trials import Trial
from persuadable.world import KINDS, World, build

SIMPLE = "buyers"
MODELS = [r for r in RULES if r != SIMPLE]
BUDGET = 0.3
WORKERS = max(1, (os.cpu_count() or 2) // 2 - 2)
SIZES = {5_000: 200, 20_000: 200, 80_000: 120}


def _pair(e: Effect) -> tuple[float, float]:
    return e.value, e.se


def compete(trial: Trial, outcome: str, seed: int, budgets=(BUDGET,)) -> list[dict]:
    """What the team sees at each budget. Each entry is a value and its error bar."""
    usual = crossfit(trial, outcome, seed=seed, threads=1)
    ordered = in_order(trial, outcome, seed=seed, threads=1)
    return [
        {
            "value": {r: _pair(usual.value(r, b)) for r in RULES},
            "lead": {r: _pair(usual.gap(r, SIMPLE, b)) for r in MODELS},
            "ordered lead": {r: _pair(ordered.gap(r, SIMPLE, b)) for r in MODELS},
            "ordered over random": {r: _pair(ordered.over_random(r, b)) for r in RULES},
            "over random": {r: _pair(usual.over_random(r, b)) for r in RULES},
            "honest": _pair(ordered.honest(b)),
        }
        for b in budgets
    ]


def world_round(world: World, n: int, seed: int) -> dict:
    trial = world.trial(n, seed)
    out = compete(trial, "buys", seed)[0]
    picks, _ = learn(trial, "buys", world.x, seed, threads=1)
    out["true"] = {
        r: float((world.gain * (place(p.priority, seed) <= BUDGET)).mean())
        for r, p in picks.items()
    }
    return out


def run(customers: Trial, out: Path, sizes: dict[int, int] = SIZES) -> None:
    """Writes one file per world and size, and skips those already there."""
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(WORKERS) as pool:
        for n, count in sizes.items():
            for kind in KINDS:
                file = out / f"{kind}-{n}.json"
                if file.exists():
                    continue
                world = build(customers, kind)
                results = list(pool.map(partial(world_round, world, n), range(count)))
                save(file, results)
                print(file.name, json.dumps(summary(results)), flush=True)


def save(file: Path, results) -> None:
    part = file.with_suffix(".part")
    part.write_text(json.dumps(results))
    part.replace(file)


def choose(result: dict, how: str) -> str:
    """best number: whichever rule scored highest.
    careful: the simple rule, unless a model's lead over it is clearly above zero, with the bar
    raised for having tried several models."""
    if how == "best number":
        return max(RULES, key=lambda r: result["value"][r][0])
    bar = norm.ppf(1 - 0.05 / (2 * len(MODELS)))
    lead = result["ordered lead"]
    ahead = [m for m in MODELS if lead[m][0] > bar * lead[m][1]]
    return max(ahead, key=lambda m: lead[m][0]) if ahead else SIMPLE


def summary(results: list[dict]) -> dict:
    out: dict = {"rounds": len(results)}
    for how in ("best number", "careful"):
        picks = [choose(r, how) for r in results]
        true = [r["true"] for r in results]
        out[how] = {
            "chose a model": _share(p != SIMPLE for p in picks),
            "chose a worse model": _share(
                p != SIMPLE and t[p] < 0.999 * t[SIMPLE] for p, t in zip(picks, true, strict=True)
            ),
            "earned": float(np.mean([t[p] for p, t in zip(picks, true, strict=True)])),
        }
    top = [choose(r, "best number") for r in results]
    truth = np.array([r["true"][p] for r, p in zip(results, top, strict=True)])
    seen = np.array([r["value"][p] for r, p in zip(results, top, strict=True)])
    honest = np.array([r["honest"] for r in results])
    out["true value of the winner"] = float(truth.mean())
    out["value reported"] = float(seen[:, 0].mean())
    out["value reported honestly"] = float(honest[:, 0].mean())
    out["interval holds"] = _share(abs(seen[:, 0] - truth) < 1.96 * seen[:, 1])
    out["simple rule"] = float(np.mean([r["true"][SIMPLE] for r in results]))
    out["best possible"] = float(np.mean([max(r["true"].values()) for r in results]))
    return out


def false_alarms(results: list[dict]) -> dict[str, float]:
    """Where everyone reacts alike, how often a model 'beats' picking by lot at the 95% bar."""
    out = {}
    for name in ("over random", "ordered over random"):
        z = np.array([[r[name][m][0] / r[name][m][1] for m in MODELS] for r in results])
        out[name] = float((abs(z) > 1.96).mean())
    return out


def _share(flags) -> float:
    return float(np.mean([bool(f) for f in flags]))
