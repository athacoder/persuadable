"""Was the trial run properly? If not, no result from it should be read."""

from __future__ import annotations

import numpy as np
from scipy.stats import chisquare, norm, rankdata

from persuadable.models import fit, folds
from persuadable.trials import Trial


def group_sizes(trial: Trial) -> float:
    """Chance of group sizes this far from plan if nobody went missing."""
    seen = np.bincount(trial.arm, minlength=len(trial.arms))
    return float(chisquare(seen, np.array(trial.share) * len(trial)).pvalue)


def imbalance(trial: Trial, arm: int) -> dict[str, float]:
    """Gap between an arm and the no-offer group, in standard deviations, per column."""
    a, b = trial.x[trial.arm == arm].astype(float), trial.x[trial.arm == 0].astype(float)
    spread = np.sqrt((a.var(0) + b.var(0)) / 2)
    gap = np.divide(a.mean(0) - b.mean(0), spread, out=np.zeros_like(spread), where=spread > 0)
    return dict(zip(trial.names, gap.tolist(), strict=True))


def guessable(trial: Trial, arm: int, k: int = 5, seed: int = 0) -> tuple[float, float]:
    """Can a model guess the group from what was known before? (AUC, p-value)

    In a proper trial it cannot do better than a coin, whatever mix of columns it uses."""
    keep = np.isin(trial.arm, (0, arm))
    x, t = trial.x[keep], (trial.arm[keep] == arm).astype(float)
    fold = folds(len(t), k, seed)
    aucs, spreads = [], []
    for f in range(k):
        test = fold == f
        guess = fit(x[~test], t[~test], seed=seed)(x[test])
        hit = t[test] == 1
        n1, n0 = hit.sum(), (~hit).sum()
        ranks = rankdata(guess)
        _, ties = np.unique(guess, return_counts=True)
        n = n1 + n0
        tied = (ties.astype(float) ** 3 - ties).sum() / (n * (n - 1.0))
        aucs.append((ranks[hit].sum() - n1 * (n1 + 1.0) / 2) / (float(n1) * n0))
        spreads.append((n + 1 - tied) / (12.0 * n1 * n0))
    auc = float(np.mean(aucs))
    return auc, float(norm.sf((auc - 0.5) / (np.sqrt(np.sum(spreads)) / k)))
