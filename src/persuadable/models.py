"""The one kind of model used everywhere, with settings fixed before any result was seen."""

from __future__ import annotations

import os
from collections.abc import Callable
from functools import partial

import lightgbm as lgb
import numpy as np

THREADS = int(os.environ.get("PERSUADABLE_THREADS") or max(1, (os.cpu_count() or 2) // 2))


def fit(x, y, weight=None, seed: int = 0, threads: int = THREADS) -> Callable:
    """Boosted trees on squared error, which estimates an average for counts, money and 0/1 alike.

    Effects are small next to the noise, so the trees are shallow and no leaf may be small.
    Returns the prediction function."""
    params = {
        "objective": "regression",
        "learning_rate": 0.05,
        "num_leaves": 8,
        "min_data_in_leaf": max(50, len(y) // 200),
        "bagging_fraction": 0.7,
        "bagging_freq": 1,
        "seed": seed,
        "num_threads": threads,
        "deterministic": True,
        "force_col_wise": True,
        "verbose": -1,
    }
    model = lgb.train(params, lgb.Dataset(x, y, weight=weight), num_boost_round=100)
    # Predicting ignores the training setting and would take every core.
    return partial(model.predict, num_threads=threads)


def folds(n: int, k: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).permutation(n) % k
