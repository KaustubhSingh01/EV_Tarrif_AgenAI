"""The price rules every published tariff must obey, checked without any solver.

All limits come from prices the zone, or the city's dynamic-price zones, have already seen.
"""

from dataclasses import dataclass, fields, replace
from typing import Self

import numpy as np

from ev_tariff.config import RulesConfig
from ev_tariff.data.panel import CityPanel, FloatArray, IntArray

HOURS_PER_DAY = 24
TOLERANCE = 1e-5  # CNY/kWh


class InfeasibleRulesError(ValueError):
    """The rules contradict each other, so no tariff can satisfy them."""


@dataclass(frozen=True)
class Yesterday:
    """What the previous day fixes for the next tariff, per zone."""

    last_price: FloatArray
    mean_price: FloatArray

    @classmethod
    def of(cls, price: FloatArray) -> Self:
        """Where a tariff of at least one day ends."""
        return cls(price[-1], price[-HOURS_PER_DAY:].mean(axis=0))

    def subset(self, zones: IntArray) -> Self:
        return replace(self, last_price=self.last_price[zones], mean_price=self.mean_price[zones])


@dataclass(frozen=True)
class Rules:
    """One value per zone, in CNY/kWh."""

    low: FloatArray
    high: FloatArray
    ramp: FloatArray  # largest change from one hour to the next
    cap: FloatArray  # largest average of the 24 prices of a day
    day_shift: FloatArray  # largest change of that average from one day to the next

    def subset(self, zones: IntArray) -> Self:
        return type(self)(*(getattr(self, field.name)[zones] for field in fields(self)))

    def mean_range(self, yesterday: Yesterday) -> tuple[FloatArray, FloatArray]:
        """Allowed daily average. A drop that the cap demands is always allowed."""
        lowest = np.minimum(yesterday.mean_price - self.day_shift, self.cap)
        return lowest, np.minimum(yesterday.mean_price + self.day_shift, self.cap)

    def assert_feasible(self, yesterday: Yesterday) -> None:
        """Raise unless a tariff exists that starts from yesterday's last price."""
        problems = []
        if not ((self.low <= self.cap) & (self.cap <= self.high)).all():
            problems.append("p_min <= p_cap <= p_max does not hold")
        steps = np.arange(1, HOURS_PER_DAY + 1)[:, None] * self.ramp
        last = yesterday.last_price
        if (last - self.ramp > self.high).any() or (last + self.ramp < self.low).any():
            problems.append("the price bounds cannot be reached from yesterday's last price")
        lowest, highest = self.mean_range(yesterday)
        if (np.maximum(self.low, last - steps).mean(axis=0) > highest).any():
            problems.append("prices cannot fall fast enough to meet the average-price limits")
        if (np.minimum(self.high, last + steps).mean(axis=0) < lowest).any():
            problems.append("prices cannot rise fast enough to meet the average-price limits")
        if problems:
            raise InfeasibleRulesError("; ".join(problems))

    def excess(self, price: FloatArray, yesterday: Yesterday) -> dict[str, FloatArray]:
        """By how much each zone breaks each rule, over one or more whole days."""
        if price.shape[0] % HOURS_PER_DAY or price.shape[1:] != self.cap.shape:
            raise ValueError(f"A tariff of shape {price.shape} does not cover whole days")
        steps = np.diff(price, axis=0, prepend=yesterday.last_price[None])
        means = price.reshape(-1, HOURS_PER_DAY, price.shape[1]).mean(axis=1)
        jumps = np.zeros_like(self.cap)
        before = yesterday
        for mean in means:
            lowest, highest = self.mean_range(before)
            jumps = np.maximum(jumps, np.maximum(lowest - mean, mean - np.maximum(highest, lowest)))
            before = Yesterday(before.last_price, mean)
        return {
            "bounds": np.maximum(self.low - price, price - self.high).max(axis=0).clip(min=0),
            "ramp": (np.abs(steps).max(axis=0) - self.ramp).clip(min=0),
            "average cap": (means.max(axis=0) - self.cap).clip(min=0),
            "day-over-day change": jumps,
        }

    def in_use(self, price: FloatArray, yesterday: Yesterday) -> dict[str, float]:
        """How often a tariff sits on a limit: shares of prices, hourly steps and zone-days."""
        near = 10 * TOLERANCE
        steps = np.abs(np.diff(price, axis=0, prepend=yesterday.last_price[None]))
        means = price.reshape(-1, HOURS_PER_DAY, price.shape[1]).mean(axis=1)
        at_bound = (price <= self.low + near) | (price >= self.high - near)
        return {
            "prices_at_a_bound": float(at_bound.mean()),
            "steps_at_the_ramp_limit": float((steps >= self.ramp - near).mean()),
            "days_at_the_average_cap": float((means >= self.cap - near).mean()),
        }

    def violations(self, price: FloatArray, yesterday: Yesterday) -> list[str]:
        """Readable list of broken rules. Empty means the tariff may be published."""
        if not np.isfinite(price).all():
            return ["price is not finite"]
        found = []
        for rule, excess in self.excess(price, yesterday).items():
            broken = int((excess > TOLERANCE).sum())
            if broken:
                found.append(f"{rule}: {broken} zones, by up to {excess.max():.5f} CNY/kWh")
        return found


def build_rules(history: CityPanel, config: RulesConfig) -> Rules:
    """Derive the limits from posted prices before the optimizer takes over."""
    posted = history.posted
    dynamic = history.zones["is_dynamic"].to_numpy(dtype=bool)
    if not dynamic.any():
        raise ValueError("At least one zone with dynamic prices is needed to set the limits")
    usual = posted[-config.cap_window_days * HOURS_PER_DAY :].mean(axis=0)
    ratio = (posted / posted.mean(axis=0))[:, dynamic]
    low_ratio, high_ratio = np.quantile(ratio, config.dynamic_ratio_quantiles)
    own_low, own_high = np.quantile(posted, config.own_price_quantiles, axis=0)
    steps = np.abs(np.diff(posted, axis=0))
    city_ramp = np.quantile(steps[:, dynamic], config.dynamic_ramp_quantile)
    return Rules(
        low=np.minimum(low_ratio * usual, own_low),
        high=np.maximum(high_ratio * usual, own_high),
        ramp=np.maximum(city_ramp, np.quantile(steps, config.own_ramp_quantile, axis=0)),
        cap=usual,
        day_shift=config.max_day_shift * usual,
    )


def fit_to_rules(target: FloatArray, rules: Rules, yesterday: Yesterday) -> FloatArray:
    """Turn a wished-for daily shape into a valid tariff, without a solver.

    Walks through the day hour by hour inside the bounds and the ramp limit. If the average is out
    of range, the whole target is lowered or raised by one amount per zone, found by bisection.
    """
    rules.assert_feasible(yesterday)

    def walk(lowered_by: FloatArray) -> FloatArray:
        price = np.empty_like(target)
        before = yesterday.last_price
        for hour, wish in enumerate(target - lowered_by):
            floor = np.maximum(rules.low, before - rules.ramp)
            ceiling = np.minimum(rules.high, before + rules.ramp)
            price[hour] = before = np.clip(wish, floor, ceiling)
        return price

    lowest, highest = rules.mean_range(yesterday)
    reach = float(np.abs(target).max() + rules.high.max() + 1)
    # `small` gives averages that are too high or just right, `large` ones that are low enough.
    small, large = np.full_like(rules.cap, -reach), np.full_like(rules.cap, reach)
    plain = walk(np.zeros_like(rules.cap)).mean(axis=0)
    goal = np.clip(plain, lowest, highest)
    for _ in range(60):
        middle = (small + large) / 2
        too_high = walk(middle).mean(axis=0) > goal
        small, large = np.where(too_high, middle, small), np.where(too_high, large, middle)
    keep = (plain >= lowest) & (plain <= highest)
    return walk(np.where(keep, 0.0, large))
