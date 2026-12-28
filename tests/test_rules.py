import numpy as np
import pytest

from persuadable.effects import scores
from persuadable.rules import RULES, Scored, crossfit, in_order, learn, place
from persuadable.world import build

MODELS = [r for r in RULES if r != "buyers"]


def true_value(world, pick, budget=0.3):
    return float((world.gain * (place(pick.priority) <= budget)).mean())


@pytest.mark.parametrize("rule", MODELS)
def test_models_find_persuadable_people(customers, rule):
    world = build(customers, "persuadable")
    trial = world.trial(40_000, 0)
    picks, _ = learn(trial, "buys", world.x)
    assert true_value(world, picks[rule]) > 1.3 * true_value(world, picks["buyers"])


def test_no_gain_is_claimed_when_everyone_reacts_alike(customers):
    world = build(customers, "alike")
    z = []
    for seed in range(60):
        scored = in_order(world.trial(2_000, seed), "buys", seed=seed)
        gaps = [scored.over_random(rule, 0.3) for rule in RULES]
        z.append([g.value / g.se for g in gaps])
    z = np.array(z)
    # Error bars that are right give a mean near 0 and a spread near 1.
    assert np.all(abs(z.mean(0)) < 0.45) and np.all(z.std(0) < 1.25)


def test_marking_a_rule_on_its_own_customers_flatters_it(customers):
    world = build(customers, "alike")
    trial = world.trial(5_000, 0)
    picks, mu = learn(trial, "buys", trial.x)
    gains = scores(trial, "buys", mu)
    own = Scored(gains, {"T": place(picks["T"].priority)}, {"T": picks["T"].arm}, np.zeros(5_000))
    fair = crossfit(trial, "buys")
    assert own.over_random("T", 0.3).value > 3 * own.over_random("T", 0.3).se
    assert fair.over_random("T", 0.3).value < 3 * fair.over_random("T", 0.3).se


def test_crossfit_estimates_match_the_truth(customers):
    world = build(customers, "persuadable")
    trial = world.trial(40_000, 5)
    scored = crossfit(trial, "buys")
    picks, _ = learn(trial, "buys", world.x)
    for rule in RULES:
        found = scored.value(rule, 0.3)
        assert abs(found.value - true_value(world, picks[rule])) < 4 * found.se


def test_places_share_the_budget_out_exactly_and_break_ties_by_lot():
    p = place(np.zeros(1_000))
    assert (p <= 0.3).sum() == 300
    assert abs(np.corrcoef(p, np.arange(1_000))[0, 1]) < 0.15
    assert place(np.array([1.0, 3.0, 2.0])) == pytest.approx([1, 1 / 3, 2 / 3])


def test_qini_is_the_area_between_the_curves():
    rng = np.random.default_rng(0)
    n = 2_000
    gains = np.column_stack([np.zeros(n), rng.normal(0.1, 1, n)])
    scored = Scored(gains, {"T": place(rng.random(n))}, {"T": np.ones(n, int)}, np.zeros(n))
    budgets = np.arange(1, n + 1) / n
    area = np.mean([scored.over_random("T", b).value for b in budgets])
    assert scored.qini("T").value == pytest.approx(area, abs=1e-3)


def test_the_winner_is_flattered_and_the_honest_number_is_not():
    # Five rules that are all worth nothing: the best number is luck.
    rng = np.random.default_rng(0)
    n, best, honest = 1_000, [], []
    for _ in range(300):
        gains = np.column_stack([np.zeros(n), rng.normal(0, 1, n)])
        places = {r: place(rng.random(n)) for r in RULES}
        arms = {r: np.ones(n, int) for r in RULES}
        scored = Scored(gains, places, arms, np.arange(n) % 4)
        best.append(max(scored.value(r, 0.3).value for r in RULES))
        honest.append(scored.honest(0.3).value)
    assert np.mean(best) > 0.01
    assert abs(np.mean(honest)) < 0.004


def test_models_are_only_marked_on_later_folds(customers):
    scored = in_order(build(customers, "alike").trial(3_000, 0), "buys")
    assert len(scored.gains) == 2_400
    assert np.bincount(scored.fold).tolist() == [600] * 4
