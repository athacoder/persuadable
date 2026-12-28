"""The same study on real people: Criteo's 14 million, half to draw trials from, some as the truth.

Criteo pooled several ad tests. The treated share is not the same everywhere, although it should be,
so each person's chance of treatment is estimated and every comparison is weighted by it."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np

from persuadable.effects import scores
from persuadable.models import THREADS, fit
from persuadable.rules import RULES, Scored, learn, place
from persuadable.study import MODELS, SIMPLE, WORKERS, choose, compete, save
from persuadable.trials import Trial

NAMES = tuple(f"f{i}" for i in range(12))
BUDGETS = (0.1, 0.3)
TRUTH = 3_000_000
SIZES = {20_000: 96, 500_000: 48, 100_000: 96}  # the two ends first


def _chance(x, arm, other_x) -> np.ndarray:
    # Shallow trees on purpose: deep ones fitted noise and were worse calibrated.
    params = {
        "objective": "binary",
        "learning_rate": 0.05,
        "num_leaves": 8,
        "min_data_in_leaf": 2000,
        "num_threads": THREADS,
        "verbose": -1,
    }
    model = lgb.train(params, lgb.Dataset(x, arm), 100)
    return model.predict(other_x, num_threads=THREADS).astype(np.float32)


def prepare(csv: Path, out: Path, seed: int = 0) -> dict:
    """Shuffle once (the file is sorted by test), estimate chances, and mark the truth group.

    `exposure` is left out: it is decided after treatment."""
    out.mkdir(parents=True, exist_ok=True)
    with duckdb.connect() as con:
        cols = ", ".join(f"{n}::FLOAT AS {n}" for n in NAMES)
        c = con.execute(
            f"SELECT {cols}, treatment::TINYINT AS arm, visit::TINYINT AS visit "
            f"FROM read_csv('{csv.as_posix()}', header = true)"
        ).fetchnumpy()
    order = np.random.default_rng(seed).permutation(len(c["arm"]))
    x = np.column_stack([np.asarray(c.pop(n)) for n in NAMES])[order]
    arm, visit = np.asarray(c["arm"])[order], np.asarray(c["visit"])[order]
    cut = len(arm) // 2
    chance = np.concatenate(
        [_chance(x[cut:], arm[cut:], x[:cut]), _chance(x[:cut], arm[:cut], x[cut:])]
    )
    # Expectations for the truth group come from people outside it.
    known = slice(cut, cut + TRUTH)
    rows = slice(0, min(cut, 2_000_000))
    mu = np.column_stack(
        [
            fit(x[rows][arm[rows] == a], visit[rows][arm[rows] == a].astype(float))(x[known])
            for a in (0, 1)
        ]
    )
    both = np.column_stack([1 - chance, chance])
    truth = Trial(
        x[known],
        arm[known],
        {"visit": visit[known].astype(float)},
        NAMES,
        ("no ads", "ads"),
        (0.15, 0.85),
        both[known],
    )
    for name, values in {
        "x": x[:cut],
        "arm": arm[:cut],
        "visit": visit[:cut],
        "chance": both[:cut],
        "truth_x": truth.x,
        "truth_gain": scores(truth, "visit", mu)[:, 1].astype(np.float32),
    }.items():
        np.save(out / f"{name}.npy", values)
    facts = audit(x, arm, visit, chance)
    (out / "audit.json").write_text(json.dumps(facts, indent=1))
    return facts


def audit(x, arm, visit, chance) -> dict:
    """How uneven the groups are, and what evening them out does to the effect."""
    w = np.where(arm == 1, 1 / chance, 1 / (1 - chance)).astype(float)
    got = arm == 1

    def gap(column, weight):
        a = np.average(column[got], weights=weight[got])
        return float(a - np.average(column[~got], weights=weight[~got]))

    even = np.ones(len(arm))
    shares = np.quantile(chance, [0.001, 0.999])
    return {
        "people": len(arm),
        "lowest and highest chance": shares.tolist(),
        "largest gap": max(abs(gap(c, even)) / float(c.std()) for c in x.T),
        "largest gap, weighted": max(abs(gap(c, w)) / float(c.std()) for c in x.T),
        "effect": gap(visit, even),
        "effect, weighted": gap(visit, w),
    }


@lru_cache(1)
def _load(folder: str) -> dict[str, np.ndarray]:
    names = ("x", "arm", "visit", "chance", "truth_x", "truth_gain")
    return {n: np.load(Path(folder) / f"{n}.npy", mmap_mode="r") for n in names}


def draw(d: dict, n: int, seed: int) -> Trial:
    rows = np.sort(np.random.default_rng(seed).choice(len(d["arm"]), n, replace=False))
    return Trial(
        np.asarray(d["x"][rows]),
        np.asarray(d["arm"][rows]),
        {"visit": np.asarray(d["visit"][rows], float)},
        NAMES,
        ("no ads", "ads"),
        (0.15, 0.85),
        np.asarray(d["chance"][rows]),
    )


def one_round(folder: str, n: int, seed: int) -> list[dict]:
    d = _load(folder)
    trial = draw(d, n, seed)
    seen = compete(trial, "visit", seed, BUDGETS)
    picks, _ = learn(trial, "visit", np.asarray(d["truth_x"]), seed, threads=1)
    gain = np.asarray(d["truth_gain"], float)
    truth = Scored(
        np.column_stack([np.zeros(len(gain)), gain]),
        {r: place(p.priority, seed) for r, p in picks.items()},
        {r: p.arm for r, p in picks.items()},
        np.zeros(len(gain)),
    )
    for out, b in zip(seen, BUDGETS, strict=True):
        out["true"] = {r: truth.value(r, b).value for r in RULES}
        gaps = {m: truth.gap(m, SIMPLE, b) for m in MODELS}
        out["true lead"] = {m: (g.value, g.se) for m, g in gaps.items()}
    return seen


def run(folder: Path, out: Path, sizes: dict[int, int] = SIZES, workers: int = WORKERS) -> None:
    """One file per trial, so a stopped run loses little."""
    out.mkdir(parents=True, exist_ok=True)
    todo = {
        n: [s for s in range(count) if not (out / f"{n}-{s}.json").exists()]
        for n, count in sizes.items()
    }
    with ProcessPoolExecutor(workers) as pool:
        for n, seeds in todo.items():
            for s, result in zip(
                seeds, pool.map(partial(one_round, str(folder), n), seeds), strict=True
            ):
                save(out / f"{n}-{s}.json", result)
                print(n, s, flush=True)


def results(out: Path, n: int) -> list[list[dict]]:
    """Finished trials of one size, grouped by budget."""
    rounds = [json.loads(f.read_text()) for f in sorted(out.glob(f"{n}-*.json"))]
    return [list(r) for r in zip(*rounds, strict=True)]


def summary(rounds: list[dict]) -> dict:
    """What each way of choosing truly brings, against always taking the simple rule.

    Every trial is judged on the same 3 million people, so their error does not average away."""
    zero = (0.0, 0.0)

    def judge(picks: list[str]) -> dict:
        lead = np.array(
            [r["true lead"].get(p, zero) for r, p in zip(rounds, picks, strict=True)], float
        )
        worse = lead[:, 0] < 0
        return {
            "chose a model": float(np.mean([p != SIMPLE for p in picks])),
            "chose a worse model": float(worse.mean()),
            "clearly worse": float((lead[:, 0] < -1.96 * lead[:, 1]).mean()),
            "lead": float(lead[:, 0].mean()),
            "se": float(np.hypot(lead[:, 1].mean(), lead[:, 0].std() / np.sqrt(len(lead)))),
        }

    winners = [choose(r, "best number") for r in rounds]
    truth = np.array([r["true"][p] for r, p in zip(rounds, winners, strict=True)])
    seen = np.array([r["value"][p][0] for r, p in zip(rounds, winners, strict=True)])
    return {
        "rounds": len(rounds),
        "simple rule": float(np.mean([r["true"][SIMPLE] for r in rounds])),
        "best number": judge(winners),
        "careful": judge([choose(r, "careful") for r in rounds]),
        "models": {m: judge([m] * len(rounds)) for m in MODELS},
        "true value of the winner": float(truth.mean()),
        "value reported": float(seen.mean()),
        "value reported honestly": float(np.mean([r["honest"][0] for r in rounds])),
    }
