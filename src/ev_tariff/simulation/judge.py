"""Scores tariffs on simulated truths and puts intervals around the differences."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ev_tariff.config import PricingConfig
from ev_tariff.data.panel import FloatArray
from ev_tariff.elasticity.estimate import DemandResponse
from ev_tariff.simulation.evaluator import Costs, World, by_day, operating_value, outcome
from ev_tariff.simulation.window import Window

DAY_DRAWS = 5  # resamples of the days per random world


def hourly_costs(pricing: PricingConfig, scenario: str = "base") -> Costs:
    costs = pricing.costs
    return Costs(
        np.array(costs.hourly(scenario)), costs.peak_charge_per_kw_day, costs.overload_per_kwh
    )


@dataclass(frozen=True)
class Judge:
    """Scores tariffs for one window against simulated truths."""

    window: Window
    costs: Costs
    response: DemandResponse

    def central_world(self, own: float | None = None) -> World:
        middle = float(np.mean(self.response.own)) if own is None else own
        cross = float(np.mean(self.response.adjacent_cross))
        return World.uniform(self.window.actual, self.window.posted, middle, cross)

    def random_worlds(self, count: int, noise: float, seed: int) -> list[World]:
        rng = np.random.default_rng(seed)
        window, response = self.window, self.response
        return [
            World.random(
                window.actual, window.posted, response.own, response.adjacent_cross, noise, rng
            )
            for _ in range(count)
        ]

    def outcome(self, price: FloatArray, world: World | None = None) -> dict[str, float]:
        demand = (world or self.central_world()).demand(price)
        first_step = self.window.start.last_price
        return outcome(price, demand, self.window.limit, self.costs, first_step)

    def value(self, price: FloatArray, world: World) -> FloatArray:
        """Operating value in CNY, days by zones."""
        return operating_value(price, world.demand(price), self.window.limit, self.costs)

    def daily(self, price: FloatArray, worlds: Sequence[World]) -> dict[str, FloatArray]:
        """City totals per world and day."""
        rows: dict[str, list[FloatArray]] = {"operating_value": [], "margin": [], "overload": []}
        for world in worlds:
            demand = world.demand(price)
            margin = (price - self.costs.hourly(price)) * demand
            over = np.maximum(demand - self.window.limit, 0)
            value = operating_value(price, demand, self.window.limit, self.costs)
            rows["operating_value"].append(value.sum(axis=1))
            rows["margin"].append(by_day(margin).sum(axis=(1, 2)))
            rows["overload"].append(by_day(over).sum(axis=(1, 2)))
        return {name: np.array(values) for name, values in rows.items()}


def interval(values: FloatArray) -> dict[str, float]:
    low, high = np.quantile(values, [0.025, 0.975])
    return {"mean": float(values.mean()), "low": float(low), "high": float(high)}


def compare(
    judge: Judge,
    prices: Mapping[str, FloatArray],
    references: Sequence[str],
    noise: float,
    worlds: int,
    seed: int,
) -> dict[str, Any]:
    """Paired comparisons over random worlds and resampled days."""
    daily = {
        name: judge.daily(price, judge.random_worlds(worlds, noise, seed))
        for name, price in prices.items()
    }
    n_days = len(judge.window.contexts)
    draws = np.random.default_rng(seed + 1).integers(0, n_days, size=(worlds, DAY_DRAWS, n_days))
    index = np.arange(worlds)[:, None, None]

    def totals(name: str, metric: str) -> FloatArray:
        return np.asarray(daily[name][metric][index, draws].sum(axis=2).ravel())

    report: dict[str, Any] = {"worlds": worlds, "days_resampled": n_days, "policies": {}}
    for name in prices:
        value = daily[name]["operating_value"].sum(axis=1)
        report["policies"][name] = {
            "operating_value_cny": {
                "mean": float(value.mean()),
                "p05": float(np.quantile(value, 0.05)),
                "standard_deviation": float(value.std()),
            },
            "overload_kwh": {
                "mean": float(daily[name]["overload"].sum(axis=1).mean()),
                "p95": float(np.quantile(daily[name]["overload"].sum(axis=1), 0.95)),
            },
            "gain_pct": {
                f"{metric}_vs_{reference}": interval(
                    100 * (totals(name, metric) / totals(reference, metric) - 1)
                )
                for metric in ("operating_value", "margin")
                for reference in references
                if reference != name
            },
        }
    return report
