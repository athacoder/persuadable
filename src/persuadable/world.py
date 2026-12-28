"""A made-up shop where the truth is known, built on the real customers of the email trial.

Each customer has a chance of buying with no offer and a gain in that chance with one. Trials are
drawn from it, and any targeting rule can then be marked against the true gains."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from persuadable.trials import Trial

KINDS = {
    "alike": "the offer adds the same for everyone",
    "buyers": "the offer adds most for those who buy most anyway",
    "persuadable": "the offer adds most for people who buy no more than others",
}


@dataclass(frozen=True)
class World:
    x: np.ndarray
    names: tuple[str, ...]
    base: np.ndarray  # chance of buying with no offer
    gain: np.ndarray  # added chance with the offer

    def trial(self, n: int, seed: int) -> Trial:
        rng = np.random.default_rng(seed)
        who = rng.integers(len(self.x), size=n)
        arm = (rng.random(n) < 0.5).astype(np.int8)
        bought = rng.random(n) < self.base[who] + self.gain[who] * arm
        y = {"buys": bought.astype(float)}
        return Trial(self.x[who], arm, y, self.names, ("no offer", "offer"), (0.5, 0.5))


def build(customers: Trial, kind: str, base: float = 0.10, gain: float = 0.05) -> World:
    """base and gain are averages. Both vary up to about fivefold between customers."""
    col = {name: customers.x[:, i] for i, name in enumerate(customers.names)}
    active = 1.0 / (1.0 + np.exp((col["recency"] - 5) / 2))  # bought lately
    likes_web = 0.2 + col["web"] * (1 - col["newbie"])  # unrelated to buying in this world
    buys = 0.25 + active
    if kind == "alike":
        shape = np.ones(len(buys))
    elif kind == "buyers":
        shape = buys
    elif kind == "persuadable":
        shape = likes_web
    else:
        raise ValueError(f"unknown world: {kind}")
    return World(
        customers.x, customers.names, base * buys / buys.mean(), gain * shape / shape.mean()
    )
