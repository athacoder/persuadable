"""Did the offer work on average, and could a trial this size have shown it?"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from persuadable.models import fit, folds
from persuadable.trials import Trial


@dataclass(frozen=True)
class Effect:
    value: float
    se: float

    @property
    def p(self) -> float:
        return float(2 * norm.sf(abs(self.value) / self.se))

    def interval(self, level: float = 0.95) -> tuple[float, float]:
        half = norm.ppf(0.5 + level / 2) * self.se
        return self.value - half, self.value + half


def plain(trial: Trial, outcome: str, arm: int) -> Effect:
    y = trial.y[outcome]
    a, b = y[trial.arm == arm], y[trial.arm == 0]
    return Effect(
        a.mean() - b.mean(), float(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))
    )


def bootstrap(trial: Trial, outcome: str, arm: int, draws: int = 2000, seed: int = 0):
    """A 95% interval that does not assume a bell curve; money is far from one."""
    rng = np.random.default_rng(seed)
    y = trial.y[outcome]
    means = []
    for group in (arm, 0):
        # Most customers spend nothing, so resample counts of the distinct amounts.
        amounts, counts = np.unique(y[trial.arm == group], return_counts=True)
        n = counts.sum()
        means.append(rng.multinomial(n, counts / n, draws) @ amounts / n)
    return tuple(np.quantile(means[0] - means[1], [0.025, 0.975]).tolist())


def expected(trial: Trial, outcome: str, k: int = 5, seed: int = 0) -> np.ndarray:
    """What each customer was expected to do under each arm, by models that never saw them."""
    y = trial.y[outcome]
    fold = folds(len(y), k, seed)
    out = np.zeros((len(y), len(trial.arms)))
    for f in range(k):
        test = fold == f
        for a in range(len(trial.arms)):
            rows = ~test & (trial.arm == a)
            out[test, a] = fit(trial.x[rows], y[rows], seed=seed)(trial.x[test])
    return out


def scores(trial: Trial, outcome: str, mu: np.ndarray) -> np.ndarray:
    """One noisy but unbiased guess at each customer's gain from each arm (AIPW).

    Unbiased however bad mu is, because the chance of each arm is known. Column 0 is zero."""
    y = trial.y[outcome]
    level = mu.copy()
    for a, share in enumerate(trial.share):
        got = trial.arm == a
        chance = share if trial.chance is None else trial.chance[got, a]
        level[got, a] += (y[got] - mu[got, a]) / chance
    return level - level[:, [0]]


def adjusted(gains: np.ndarray, arm: int) -> Effect:
    g = gains[:, arm]
    return Effect(float(g.mean()), float(g.std(ddof=1) / np.sqrt(len(g))))


def holm(p: list[float]) -> list[float]:
    """p-values corrected for having asked several questions of one trial."""
    order = np.argsort(p)
    worst, out = 0.0, [0.0] * len(p)
    for i, j in enumerate(order):
        worst = max(worst, min(1.0, (len(p) - i) * p[j]))
        out[j] = worst
    return out


def smallest_visible(sd: float, n_arm: float, n_none: float, power=0.8, alpha=0.05) -> float:
    """The smallest true effect a trial of this size notices with the given power."""
    return float((norm.ppf(1 - alpha / 2) + norm.ppf(power)) * sd * np.sqrt(1 / n_arm + 1 / n_none))
