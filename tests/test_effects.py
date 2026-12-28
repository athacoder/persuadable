import numpy as np
import pytest

from persuadable import effects as e
from persuadable.world import build


def test_intervals_hold_the_planted_effect(customers):
    world = build(customers, "buyers")
    truth = world.gain.mean()
    plain_hits = adjusted_hits = 0
    for seed in range(100):
        trial = world.trial(3_000, seed)
        lo, hi = e.plain(trial, "buys", 1).interval()
        plain_hits += lo < truth < hi
        gains = e.scores(trial, "buys", e.expected(trial, "buys", k=2, seed=seed))
        lo, hi = e.adjusted(gains, 1).interval()
        adjusted_hits += lo < truth < hi
    assert plain_hits >= 88 and adjusted_hits >= 88


def test_adjusting_removes_noise_the_past_explains(customers):
    rng = np.random.default_rng(0)
    arm = rng.integers(0, 2, len(customers)).astype(np.int8)
    y = customers.x[:, 0] + rng.normal(0, 1, len(arm)) + 0.1 * arm
    trial = type(customers)(
        customers.x, arm, {"y": y}, customers.names, ("none", "one"), (0.5, 0.5)
    )
    before = e.plain(trial, "y", 1)
    after = e.adjusted(e.scores(trial, "y", e.expected(trial, "y")), 1)
    assert after.se < before.se / 2.5
    lo, hi = after.interval()
    assert lo < 0.1 < hi


def test_scores_stay_unbiased_with_useless_expectations(customers):
    world = build(customers, "alike")
    trial = world.trial(200_000, 3)
    silly = np.full((len(trial), 2), 0.9)
    lo, hi = e.adjusted(e.scores(trial, "buys", silly), 1).interval(0.999)
    assert lo < world.gain.mean() < hi


def test_the_size_formula_matches_simulated_trials():
    rng = np.random.default_rng(0)
    n, rate = 4_000, 0.1
    effect = e.smallest_visible(np.sqrt(rate * (1 - rate)), n, n)
    a = rng.binomial(n, rate + effect, 4_000) / n
    b = rng.binomial(n, rate, 4_000) / n
    z = (a - b) / np.sqrt(a * (1 - a) / n + b * (1 - b) / n)
    assert np.mean(z > 1.96) == pytest.approx(0.8, abs=0.04)


def test_holm_by_hand():
    assert e.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_bootstrap_agrees_with_the_formula(customers):
    lo, hi = e.plain(customers, "visit", 1).interval()
    assert e.bootstrap(customers, "visit", 1) == pytest.approx((lo, hi), abs=0.002)
