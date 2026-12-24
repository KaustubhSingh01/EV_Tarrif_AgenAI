"""Joint scenarios of demand and price response for the risk-aware optimizer.

Demand scenarios reuse whole days of past forecast errors, so errors stay correlated from hour to
hour and all zones share the same kind of day. An error is stored relative to the width of the
interval forecast for its hour and is replayed on a zone of similar size. With few past days this
gives many distinct scenarios that still reflect how uncertain each zone and hour is.

The most extreme errors are trimmed. They come from the rare days when new chargers open and demand
jumps tenfold. A few dozen scenarios would show such a day to a handful of random zones and give it
far too much weight there.
"""

from dataclasses import dataclass

import numpy as np

from ev_tariff.config import Band
from ev_tariff.data.panel import BoolArray, FloatArray
from ev_tariff.optimization.response import Response, affine_response

SIZE_CLASSES = 5
MIN_WIDTH = 0.02  # share of the zone level, so that a very narrow interval cannot blow up an error


@dataclass(frozen=True)
class DayForecast:
    """Forecast for one or more days. Arrays end in hours by zones."""

    point: FloatArray
    raw_low: FloatArray
    raw_high: FloatArray
    level: FloatArray

    @property
    def spread(self) -> FloatArray:
        return self.raw_high - self.raw_low + MIN_WIDTH * self.level

    def days(self, chosen: int | BoolArray) -> "DayForecast":
        return DayForecast(
            self.point[chosen], self.raw_low[chosen], self.raw_high[chosen], self.level[chosen]
        )


def past_errors(actual: FloatArray, forecast: DayForecast, trim: float) -> FloatArray:
    """Standardized out-of-sample errors, days by hours by zones."""
    errors = (actual - forecast.point) / forecast.spread
    lowest, highest = np.quantile(errors, [trim, 1 - trim])
    return np.clip(errors, lowest, highest)


def demand_scenarios(
    forecast: DayForecast,
    errors: FloatArray,
    ceiling: FloatArray,
    count: int,
    rng: np.random.Generator,
) -> FloatArray:
    """Scenarios by hours by zones, in kWh per hour. `ceiling` is what each zone can deliver."""
    days, _, zones = errors.shape
    rounds = -(-count // days)
    chosen = np.concatenate([rng.permutation(days) for _ in range(rounds)])[:count]
    rank = np.argsort(np.argsort(forecast.level.mean(axis=0), kind="stable"), kind="stable")
    size_class = rank * SIZE_CLASSES // zones
    result = np.empty((count, *forecast.point.shape))
    for index, day in enumerate(chosen):
        donor = np.arange(zones)
        for group in range(SIZE_CLASSES):
            members = np.flatnonzero(size_class == group)
            donor[members] = rng.permutation(members)
        result[index] = forecast.point + errors[day][:, donor] * forecast.spread
    return np.clip(result, 0.0, ceiling)


def response_scenarios(
    forecast: DayForecast,
    errors: FloatArray,
    ceiling: FloatArray,
    reference: FloatArray,
    usual_price: FloatArray,
    own: Band,
    cross: Band,
    count: int,
    seed: int,
) -> list[Response]:
    """Demand scenarios, each with its own price response drawn for every zone."""
    rng = np.random.default_rng(seed)
    demand = demand_scenarios(forecast, errors, ceiling, count, rng)
    zones = forecast.point.shape[1]
    return [
        affine_response(
            scenario,
            reference,
            rng.uniform(*own, zones),
            rng.uniform(*cross, zones),
            usual_price,
        )
        for scenario in demand
    ]
