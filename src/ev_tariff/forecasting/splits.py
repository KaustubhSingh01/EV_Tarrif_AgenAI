"""Rolling-origin splits on whole days. No timestamp is ever divided between train and score."""

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

from ev_tariff.config import ForecastConfig
from ev_tariff.data.panel import BoolArray, CityPanel


@dataclass(frozen=True)
class Block:
    """Train on the days before `score[0]`, then predict every day in `score`."""

    name: str
    train: tuple[date, ...]
    score: tuple[date, ...]

    def __post_init__(self) -> None:
        if not self.train or not self.score or max(self.train) >= min(self.score):
            raise ValueError(f"{self.name}: training days must come before scored days")


def day_range(first: date, last: date) -> tuple[date, ...]:
    return tuple(first + timedelta(days=offset) for offset in range((last - first).days + 1))


def tuning_folds(config: ForecastConfig) -> list[Block]:
    return [
        Block(
            f"fold {number}",
            day_range(config.train_start, first - timedelta(days=1)),
            day_range(first, last),
        )
        for number, (first, last) in enumerate(config.folds, start=1)
    ]


def holdout_block(config: ForecastConfig) -> Block:
    first, last = config.holdout
    return Block(
        "holdout",
        day_range(config.train_start, first - timedelta(days=1)),
        day_range(first, last),
    )


def unseen_zones(panel: CityPanel, share: float, seed: int) -> BoolArray:
    """A seeded sample of zones, balanced over CBD and dynamic pricing, to hide from training."""
    rng = np.random.default_rng(seed)
    cbd = panel.zones["is_cbd"].to_numpy(dtype=bool)
    dynamic = panel.zones["is_dynamic"].to_numpy(dtype=bool)
    hidden = np.zeros(panel.n_zones, dtype=bool)
    for is_cbd in (False, True):
        for is_dynamic in (False, True):
            members = np.flatnonzero((cbd == is_cbd) & (dynamic == is_dynamic))
            hidden[rng.permutation(members)[: round(share * members.size)]] = True
    return hidden
