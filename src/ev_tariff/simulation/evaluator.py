"""An independent simulator that decides how well a tariff would have worked.

It starts from the demand that really happened and never sees a forecast. Its response has a
different form from the optimizer's straight lines:

    own response    actual demand x (price / actual price) ^ elasticity
    shifting        a logit split between hours up to two apart, driven by relative price changes

Shifting moves energy between hours and never creates it. At the actual historical prices the
simulator returns the actual demand exactly.
"""

from dataclasses import dataclass, replace
from typing import Self

import numpy as np

from ev_tariff.config import Band
from ev_tariff.data.panel import FloatArray, IntArray
from ev_tariff.optimization.response import (
    DISTANCE_WEIGHT,
    MAX_SHIFT_SHARE,
    Link,
    Response,
    total_per_hour,
)
from ev_tariff.optimization.rules import HOURS_PER_DAY

LOGIT_SCALE = 4.0  # how sharply drivers react to a relative price difference between two hours
MIN_CURVATURE = 0.05


@dataclass(frozen=True)
class World:
    """One possible truth: actual demand and prices, plus how drivers in each zone react."""

    actual: FloatArray  # hours by zones, kWh per hour
    posted: FloatArray  # the prices that were really charged
    own: FloatArray  # total own-price elasticity of each zone, <= 0
    cross: FloatArray  # elasticity to the price one hour away, >= 0

    @classmethod
    def uniform(cls, actual: FloatArray, posted: FloatArray, own: float, cross: float) -> Self:
        zones = actual.shape[1]
        return cls(actual, posted, np.full(zones, own), np.full(zones, cross))

    @classmethod
    def random(
        cls,
        actual: FloatArray,
        posted: FloatArray,
        own: Band,
        cross: Band,
        noise: float,
        rng: np.random.Generator,
    ) -> Self:
        """Elasticities drawn per zone, and demand multiplied by noise with mean one."""
        zones = int(actual.shape[1])
        shocks = np.exp(rng.normal(-(noise**2) / 2, noise, size=actual.shape))
        return cls(
            actual * shocks,
            posted,
            own=rng.uniform(own[0], own[1], zones),
            cross=rng.uniform(cross[0], cross[1], zones),
        )

    def subset(self, zones: IntArray) -> Self:
        return replace(
            self,
            actual=self.actual[:, zones],
            posted=self.posted[:, zones],
            own=self.own[zones],
            cross=self.cross[zones],
        )

    def _shares(self) -> tuple[FloatArray, list[FloatArray]]:
        """Split the own response into lost demand and shifted demand.

        Shifting to all four nearby hours is limited to 90% of the own response, so weaker price
        response also means less shifting, and no response means none.
        """
        reach = 2 * sum(DISTANCE_WEIGHT)
        cross = np.minimum(self.cross, MAX_SHIFT_SHARE * -self.own / reach)
        lost = self.own + reach * cross
        return lost, [2 * cross * weight / LOGIT_SCALE for weight in DISTANCE_WEIGHT]

    def _parts(self, price: FloatArray) -> tuple[FloatArray, list[tuple[FloatArray, FloatArray]]]:
        lost, shares = self._shares()
        change = np.log(price / self.posted)
        kept = self.actual * np.exp(lost * change)
        flows = []
        for distance, share in enumerate(shares, start=1):
            here, there = kept[:-distance], kept[distance:]
            lean = np.tanh(LOGIT_SCALE * (change[:-distance] - change[distance:]) / 2)
            flows.append((share * np.minimum(here, there), lean))
        return kept, flows

    def demand(self, price: FloatArray) -> FloatArray:
        if price.shape != self.actual.shape or not (price > 0).all():
            raise ValueError("The tariff must be positive and cover every hour and zone")
        result, flows = self._parts(price)
        result = result.copy()
        for distance, (pool, lean) in enumerate(flows, start=1):
            result[:-distance] -= pool * lean
            result[distance:] += pool * lean
        return result

    def linearize(self, price: FloatArray) -> Response:
        """Exact slopes of simulated demand at one tariff. Only the oracle may use this."""
        return self._local_model(price)[0]

    def margin_curvature(self, price: FloatArray, cost: FloatArray) -> Response:
        """Slopes whose quadratic form follows the real curvature of the margin.

        Demand falls ever more slowly as the price rises, so the margin bends less than a straight
        demand line would suggest. Hours where it would not bend at all keep a little curvature.
        """
        local, lost = self._local_model(price)
        kept_share = 1 + (lost - 1) * (1 - cost[:, None] / price) / 2
        kept_slope = lost * self._parts(price)[0] / price
        own = local.own + kept_slope * (np.maximum(kept_share, MIN_CURVATURE) - 1)
        links = tuple(Link(mean, mean) for mean in (link.mean.clip(min=0) for link in local.links))
        spare = MIN_CURVATURE * np.abs(local.own)
        own = np.minimum(own, -total_per_hour([link.forward for link in links]) - spare)
        return Response(local.base, price, own, links)

    def _local_model(self, price: FloatArray) -> tuple[Response, FloatArray]:
        lost, shares = self._shares()
        kept, flows = self._parts(price)
        kept_slope = lost * kept / price
        own = kept_slope.copy()
        links = []
        for distance, (share, (pool, lean)) in enumerate(zip(shares, flows, strict=True), start=1):
            here, there = slice(None, -distance), slice(distance, None)
            steepness = pool * (1 - lean**2) * LOGIT_SCALE / 2
            smaller_here = kept[here] <= kept[there]
            to_first = steepness / price[here] + smaller_here * share * kept_slope[here] * lean
            to_second = -steepness / price[there] + ~smaller_here * share * kept_slope[there] * lean
            own[here] -= to_first
            own[there] += to_second
            forward, backward = np.zeros_like(kept), np.zeros_like(kept)
            forward[here], backward[here] = to_first, -to_second
            links.append(Link(forward, backward))
        return Response(self.demand(price), price, own, tuple(links)), lost


@dataclass(frozen=True)
class Costs:
    energy: FloatArray  # CNY/kWh for the 24 hours of a day
    peak_charge: float  # CNY per kW of each zone's daily peak
    overload: float  # CNY per kWh above the local limit

    def hourly(self, like: FloatArray) -> FloatArray:
        return np.resize(self.energy, (len(like), 1))


def by_day(values: FloatArray) -> FloatArray:
    """Hours by zones to days by hours by zones."""
    return values.reshape(-1, HOURS_PER_DAY, values.shape[1])


def operating_value(
    price: FloatArray, demand: FloatArray, limit: FloatArray, costs: Costs
) -> FloatArray:
    """Margin minus peak charges and overload costs, in CNY per day and zone."""
    margin = by_day((price - costs.hourly(price)) * demand).sum(axis=1)
    peaks = by_day(demand).max(axis=1)
    over = by_day(np.maximum(demand - limit, 0)).sum(axis=1)
    return np.asarray(margin - costs.peak_charge * peaks - costs.overload * over)


def outcome(
    price: FloatArray, demand: FloatArray, limit: FloatArray, costs: Costs, first_step: FloatArray
) -> dict[str, float]:
    """Everything reported about one policy. `first_step` is the last price before the window."""
    energy = float(demand.sum())
    revenue = float((price * demand).sum())
    city = demand.sum(axis=1).reshape(-1, HOURS_PER_DAY)
    over = np.maximum(demand - limit, 0)
    steps = np.abs(np.diff(price, axis=0, prepend=first_step[None]))
    zone_peaks = by_day(demand).max(axis=1)
    return {
        "operating_value_cny": float(operating_value(price, demand, limit, costs).sum()),
        "margin_cny": float(((price - costs.hourly(price)) * demand).sum()),
        "revenue_cny": revenue,
        "energy_kwh": energy,
        "average_price": float(price.mean()),
        "average_price_paid": revenue / energy,
        "zone_peaks_kw": float(zone_peaks.sum(axis=1).mean()),
        "city_peak_kw": float(city.max(axis=1).mean()),
        "peak_to_average": float((city.max(axis=1) / city.mean(axis=1)).mean()),
        "load_factor": float((city.mean(axis=1) / city.max(axis=1)).mean()),
        "overload_hours_share": float((over > 0).mean()),
        "overload_kwh": float(over.sum()),
        "mean_hourly_step": float(steps.mean()),
        "max_hourly_step": float(steps.max()),
    }


def hourly_profile(price: FloatArray, demand: FloatArray) -> dict[str, FloatArray]:
    """The average day of the whole city, hour by hour."""
    load = by_day(demand).sum(axis=(0, 2))
    return {
        "load_kw": load * HOURS_PER_DAY / len(price),
        "price_paid": by_day(price * demand).sum(axis=(0, 2)) / load,
        "average_price": by_day(price).mean(axis=(0, 2)),
    }
