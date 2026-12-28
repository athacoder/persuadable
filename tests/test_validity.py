import numpy as np

from persuadable.validity import group_sizes, guessable, imbalance


def test_a_proper_trial_passes(customers):
    assert group_sizes(customers) > 0.001
    assert max(abs(g) for g in imbalance(customers, 1).values()) < 0.05
    auc, p = guessable(customers, 1)
    assert abs(auc - 0.5) < 0.02 and p > 0.001


def test_missing_customers_are_noticed(customers):
    rng = np.random.default_rng(0)
    lost = (customers.arm == 1) & (rng.random(len(customers)) < 0.1)
    assert group_sizes(customers.take(~lost)) < 0.001


def test_a_group_picked_by_habit_is_noticed_even_with_the_right_size(customers):
    # Averages match in every column; only a pair of columns gives the group away.
    web, phone = customers.x[:, 8], customers.x[:, 7]
    odd = np.where(web == phone, 0.55, 0.45)
    rng = np.random.default_rng(1)
    arm = (rng.random(len(customers)) < odd).astype(np.int8)
    rigged = type(customers)(
        customers.x, arm, customers.y, customers.names, ("none", "one"), (0.5, 0.5)
    )
    assert group_sizes(rigged) > 0.001
    assert max(abs(g) for g in imbalance(rigged, 1).values()) < 0.05
    assert guessable(rigged, 1)[1] < 0.001


def test_the_guessing_check_rarely_cries_wolf(customers):
    small = customers.take(slice(0, 2_000))
    rng = np.random.default_rng(2)
    alarms = 0
    for seed in range(100):
        arm = rng.integers(0, 2, len(small)).astype(np.int8)
        fair = type(small)(small.x, arm, small.y, small.names, ("none", "one"), (0.5, 0.5))
        alarms += guessable(fair, 1, seed=seed)[1] < 0.05
    assert alarms <= 12  # 5 expected; more than 12 happens about once in 700
