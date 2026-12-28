"""Random trials: who was in them, what they were given, and what they did next."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np


@dataclass(frozen=True)
class Trial:
    x: np.ndarray  # one row per customer, known before the trial
    arm: np.ndarray  # 0 is the group that got nothing
    y: dict[str, np.ndarray]
    names: tuple[str, ...]  # columns of x
    arms: tuple[str, ...]
    share: tuple[float, ...]  # planned share of each arm
    chance: np.ndarray | None = None  # each customer's own chance of each arm, if it varied

    def __len__(self) -> int:
        return len(self.arm)

    def take(self, rows) -> Trial:
        y = {k: v[rows] for k, v in self.y.items()}
        chance = None if self.chance is None else self.chance[rows]
        return Trial(self.x[rows], self.arm[rows], y, self.names, self.arms, self.share, chance)


def _columns(path: Path, sql: str) -> dict[str, np.ndarray]:
    with duckdb.connect() as con:
        source = f"read_csv('{path.as_posix()}', header = true)"
        return con.execute(sql.format(source=source)).fetchnumpy()


def hillstrom(path: str | Path) -> Trial:
    """The 2008 MineThatData email trial: men's email, women's email or none, a third each."""
    c = _columns(
        Path(path),
        """SELECT recency, history, mens, womens, newbie,
             (zip_code = 'Urban')::INT AS urban, (zip_code = 'Rural')::INT AS rural,
             (channel IN ('Phone', 'Multichannel'))::INT AS phone,
             (channel IN ('Web', 'Multichannel'))::INT AS web,
             CASE segment WHEN 'No E-Mail' THEN 0 WHEN 'Mens E-Mail' THEN 1
                          WHEN 'Womens E-Mail' THEN 2 END AS arm,
             visit, conversion, spend
           FROM {source}""",
    )
    outcomes = ("visit", "conversion", "spend")
    names = tuple(k for k in c if k not in (*outcomes, "arm"))
    return Trial(
        x=np.column_stack([c[k] for k in names]).astype(np.float32),
        arm=np.asarray(c["arm"], np.int8),
        y={k: np.asarray(c[k], float) for k in outcomes},
        names=names,
        arms=("no email", "men's email", "women's email"),
        share=(1 / 3, 1 / 3, 1 / 3),
    )
