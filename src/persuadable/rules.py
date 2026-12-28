"""Ways to pick who gets the offer, and what each pick was worth.

A rule gives every customer a priority and, if there are several offers, which one to send."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from persuadable.effects import Effect, scores
from persuadable.models import THREADS, fit, folds
from persuadable.trials import Trial

RULES = {
    "buyers": "Likely buyers",
    "S": "S-learner",
    "T": "T-learner",
    "X": "X-learner",
    "DR": "DR-learner",
}


@dataclass(frozen=True)
class Pick:
    priority: np.ndarray
    arm: np.ndarray


def learn(train: Trial, outcome: str, new: np.ndarray, seed: int = 0, threads: int = THREADS):
    """Fit every rule on one set of customers and apply it to others.

    Returns the picks and what each new customer is expected to do under each arm."""
    x, t, y = train.x, train.arm, train.y[outcome]
    offers = range(1, len(train.arms))

    def model(rows, target):
        return fit(x[rows], target, seed=seed, threads=threads)

    def tell(arm, features):
        return np.column_stack([features, np.repeat(np.int8(arm), len(features))])

    level = [model(t == a, y[t == a]) for a in range(len(train.arms))]
    mu = np.column_stack([m(new) for m in level])

    everyone = np.ones(len(y), bool)
    likely = model(everyone, y)(new)
    best = 1 + int(np.argmax([y[t == a].mean() for a in offers]))

    # One column per offer would be needed if three or more offers had no natural order.
    joint = fit(np.column_stack([x, t]), y, seed=seed, threads=threads)
    s_none = joint(tell(0, new))

    # The DR learner needs expectations from models that did not see the customer.
    half = folds(len(y), 2, seed + 1)
    seen = np.zeros((len(y), len(train.arms)))
    for h in range(2):
        for a in range(len(train.arms)):
            rows = (half != h) & (t == a)
            seen[half == h, a] = model(rows, y[rows])(x[half == h])
    target = scores(train, outcome, seen)

    gains = {"S": [], "T": [], "X": [], "DR": []}
    for a in offers:
        gains["S"].append(joint(tell(a, new)) - s_none)
        gains["T"].append(mu[:, a] - mu[:, 0])
        got, none = t == a, t == 0
        from_got = model(got, y[got] - level[0](x[got]))(new)
        from_none = model(none, level[a](x[none]) - y[none])(new)
        w = train.share[a] / (train.share[a] + train.share[0])
        gains["X"].append(w * from_none + (1 - w) * from_got)
        gains["DR"].append(model(everyone, target[:, a])(new))

    picks = {"buyers": Pick(likely, np.full(len(new), best))}
    for name, g in gains.items():
        g = np.column_stack(g)
        picks[name] = Pick(g.max(1), 1 + g.argmax(1))
    return picks, mu


def place(priority: np.ndarray, seed: int = 0) -> np.ndarray:
    """Each customer's place in the queue, from just above 0 (first) to 1. Ties are drawn by lot."""
    lot = np.random.default_rng(seed).permutation(len(priority))
    out = np.empty(len(priority))
    out[np.lexsort((lot, -priority))] = np.arange(1, len(priority) + 1) / len(priority)
    return out


@dataclass(frozen=True)
class Scored:
    """Every customer placed by every rule, using models that never saw that customer."""

    gains: np.ndarray  # noisy, unbiased gain from each arm
    places: dict[str, np.ndarray]
    arms: dict[str, np.ndarray]
    fold: np.ndarray  # in the order the folds were marked

    def earned(self, rule: str) -> np.ndarray:
        return self.gains[np.arange(len(self.gains)), self.arms[rule]]

    def value(self, rule: str, budget: float) -> Effect:
        """Extra outcome per customer when this share of customers gets the offer."""
        return _mean((self.places[rule] <= budget) * self.earned(rule))

    def gap(self, rule: str, other: str, budget: float) -> Effect:
        """The same, as a difference between two rules on the same customers."""
        a = (self.places[rule] <= budget) * self.earned(rule)
        return _mean(a - (self.places[other] <= budget) * self.earned(other))

    def over_random(self, rule: str, budget: float) -> Effect:
        """Against giving the same offers to the same number of people picked by lot."""
        return _mean(((self.places[rule] <= budget) - budget) * self.earned(rule))

    def honest(self, budget: float) -> Effect:
        """What choosing by best number earns, each time marked on customers who had no say.

        In every fold, take the rule that led in the folds before it. Only for in_order scores."""
        got = {r: (self.places[r] <= budget) * self.earned(r) for r in self.places}
        parts = []
        for f in np.unique(self.fold)[1:]:
            before = self.fold < f
            leader = max(got, key=lambda r: got[r][before].mean())
            parts.append(got[leader][self.fold == f])
        return _mean(np.concatenate(parts))

    def qini(self, rule: str) -> Effect:
        """The gap to random picking, averaged over every budget (area between the curves)."""
        return _mean((0.5 - self.places[rule]) * self.earned(rule))


def _mean(v: np.ndarray) -> Effect:
    return Effect(float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v))))


def crossfit(
    trial: Trial, outcome: str, k: int = 5, seed: int = 0, threads: int = THREADS
) -> Scored:
    """Mark every customer with models trained on the other folds.

    Uses the whole trial, so the values are good, but folds share training customers and noise
    passes the usual 95% bar about twice as often as it should. Test with in_order instead."""
    fold = folds(len(trial), k, seed)
    return _mark(trial, outcome, [(fold != f, fold == f) for f in range(k)], seed, threads)


def in_order(
    trial: Trial, outcome: str, k: int = 5, seed: int = 0, threads: int = THREADS
) -> Scored:
    """Mark each fold with models trained only on the folds before it (Wager 2024).

    The first fold is never marked and early models are weaker, but the error bars are right."""
    fold = folds(len(trial), k, seed)
    return _mark(trial, outcome, [(fold < f, fold == f) for f in range(1, k)], seed, threads)


def _mark(trial: Trial, outcome: str, splits, seed: int, threads: int) -> Scored:
    n = len(trial)
    mu = np.zeros((n, len(trial.arms)))
    places = {r: np.zeros(n) for r in RULES}
    arms = {r: np.zeros(n, int) for r in RULES}
    marked = np.zeros(n, bool)
    order = np.zeros(n, int)
    for i, (train, test) in enumerate(splits):
        picks, mu[test] = learn(trial.take(train), outcome, trial.x[test], seed, threads)
        marked |= test
        order[test] = i
        for r, pick in picks.items():
            places[r][test] = place(pick.priority, seed)
            arms[r][test] = pick.arm
    return Scored(
        scores(trial, outcome, mu)[marked],
        {r: p[marked] for r, p in places.items()},
        {r: a[marked] for r, a in arms.items()},
        order[marked],
    )
