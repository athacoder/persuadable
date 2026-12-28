import os

os.environ.setdefault("PERSUADABLE_THREADS", "1")  # the tests themselves run side by side

import numpy as np
import pytest

from persuadable.trials import Trial

NAMES = ("recency", "history", "mens", "womens", "newbie", "urban", "rural", "phone", "web")


@pytest.fixture(scope="session")
def customers() -> Trial:
    """Made-up customers with the email trial's columns, so tests need no download."""
    rng = np.random.default_rng(7)
    n = 20_000
    flags = rng.random((n, 7)) < 0.5
    x = np.column_stack([rng.integers(1, 13, n), rng.gamma(2, 120, n), flags]).astype(np.float32)
    arm = rng.integers(0, 3, n).astype(np.int8)
    y = {"visit": (rng.random(n) < 0.1 + 0.05 * (arm == 1)).astype(float)}
    return Trial(x, arm, y, NAMES, ("none", "one", "two"), (1 / 3, 1 / 3, 1 / 3))
