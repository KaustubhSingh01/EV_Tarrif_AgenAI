"""Pricing policies. Each turns what is known at 00:00 into 24 hourly prices per zone."""

from dataclasses import dataclass, replace
from datetime import date
from typing import Literal, Self

import numpy as np

from ev_tariff.config import PricingConfig
from ev_tariff.data.panel import CityPanel, FloatArray
from ev_tariff.elasticity.estimate import DemandResponse
from ev_tariff.optimization.formulation import Feeders, TariffProblem, Weights
from ev_tariff.optimization.guardrails import Decision, publishable_tariff, with_solver
from ev_tariff.optimization.limits import charger_limit, local_limit, whole_day
from ev_tariff.optimization.response import affine_response
from ev_tariff.optimization.robust import DayForecast, response_scenarios
from ev_tariff.optimization.rules import (
    HOURS_PER_DAY,
    Rules,
    Yesterday,
    build_rules,
    fit_to_rules,
)

RULE_BASED = "RULE_BASED"  # status of tariffs that need no solver
Fairness = Literal["none", "average", "average and bill"]


@dataclass(frozen=True)
class PriceContext:
    """What is known about prices and limits at 00:00, without any forecast."""

    day: date
    reference: FloatArray  # yesterday's posted prices, hour by hour
    limit: FloatArray  # kW, hours by zones
    charger_limit: FloatArray  # kW, one per zone
    rules: Rules
    yesterday: Yesterday  # where the policy's own last tariff ended
    usual_shape: FloatArray  # typical hourly price profile of the city


@dataclass(frozen=True)
class DayContext(PriceContext):
    """Everything known when the tariff for one day is published."""

    forecast: DayForecast
    errors: FloatArray  # standardized forecast errors of earlier days


@dataclass(frozen=True)
class Settings:
    """One configuration of the optimizer. Sweeps vary these fields."""

    risk_weight: float
    smoothness: float
    cost_scenario: str = "base"
    peak_multiplier: float = 1.0
    fairness: Fairness = "average"
    feeders: Feeders | None = None

    @classmethod
    def deployed(cls, pricing: PricingConfig) -> Self:
        optimizer = pricing.optimizer
        return cls(optimizer.risk_weight, optimizer.smoothness, fairness=optimizer.fairness)

    def rules(self, rules: Rules) -> Rules:
        """Without the fairness cap, only the price bounds limit the daily average."""
        return replace(rules, cap=rules.high) if self.fairness == "none" else rules


def usual_price_shape(history: CityPanel) -> FloatArray:
    """Median hourly price of the dynamic-price zones, relative to each zone's average."""
    dynamic = history.zones["is_dynamic"].to_numpy(dtype=bool)
    posted = history.posted[:, dynamic]
    relative = (posted / posted.mean(axis=0)).reshape(-1, HOURS_PER_DAY, posted.shape[1])
    return np.asarray(np.median(relative, axis=(0, 2)))


def price_context(
    panel: CityPanel,
    day: date,
    takeover: date,
    pricing: PricingConfig,
    grid_share: float | None = None,
) -> PriceContext:
    """Collect what the days before `day` say. The price rules stay as they were at `takeover`.

    The benchmark and the daily job both start here, so they cannot see different limits.
    """
    history, before = panel.before(day), panel.before(takeover)
    share = pricing.limits.grid_share_of_peak if grid_share is None else grid_share
    charger = charger_limit(history, pricing.limits.pile_power_quantile)
    return PriceContext(
        day=day,
        reference=history.posted[-HOURS_PER_DAY:],
        limit=whole_day(local_limit(history, charger, share)),
        charger_limit=charger,
        rules=build_rules(before, pricing.rules),
        yesterday=Yesterday.of(history.posted),
        usual_shape=usual_price_shape(before),
    )


def flat_tariff(context: PriceContext) -> Decision:
    """One price all day, at the zone's usual average, which is also the fairness cap."""
    wish = np.tile(context.rules.cap, (HOURS_PER_DAY, 1))
    price = fit_to_rules(wish, context.rules, context.yesterday)
    return Decision(price, RULE_BASED, False, None, 0.0)


def time_of_use_tariff(context: PriceContext, rules: Rules | None = None) -> Decision:
    """The city's typical daily price shape at the zone's usual average. Also the fallback."""
    wish = context.usual_shape[:, None] * context.rules.cap
    price = fit_to_rules(wish, rules or context.rules, context.yesterday)
    return Decision(price, RULE_BASED, False, None, 0.0)


def tariff_problem(
    context: DayContext,
    settings: Settings,
    pricing: PricingConfig,
    response: DemandResponse,
    stochastic: bool,
    seed: int,
) -> TariffProblem:
    costs, optimizer = pricing.costs, pricing.optimizer
    if stochastic:
        scenarios = response_scenarios(
            context.forecast,
            context.errors,
            context.charger_limit,
            context.reference,
            context.rules.cap,
            response.own,
            response.adjacent_cross,
            optimizer.scenario_count,
            seed + context.day.toordinal(),
        )
    else:
        scenarios = [
            affine_response(
                context.forecast.point, context.reference, *response.middle, context.rules.cap
            )
        ]
    return TariffProblem(
        scenarios=scenarios,
        cost=np.array(costs.hourly(settings.cost_scenario)),
        limit=context.limit,
        rules=settings.rules(context.rules),
        yesterday=context.yesterday,
        weights=Weights(
            peak_charge=costs.peak_charge_per_kw_day * settings.peak_multiplier,
            overload=costs.overload_per_kwh,
            tail=costs.overload_per_kwh * settings.risk_weight if stochastic else 0.0,
            cvar_level=optimizer.cvar_level,
            smoothness=settings.smoothness,
        ),
        feeders=settings.feeders,
        bill_neutral=settings.fairness == "average and bill",
    )


def optimized_tariff(
    context: DayContext,
    settings: Settings,
    pricing: PricingConfig,
    response: DemandResponse,
    stochastic: bool,
    seed: int,
) -> Decision:
    """Solve for one day. If anything fails, the time-of-use tariff is used and flagged."""
    rules = settings.rules(context.rules)
    return publishable_tariff(
        lambda: tariff_problem(context, settings, pricing, response, stochastic, seed),
        fallback=time_of_use_tariff(context, rules).price,
        rules=rules,
        yesterday=context.yesterday,
        solver=with_solver(pricing.optimizer.solver, pricing.optimizer.time_limit_seconds),
        label=str(context.day),
    )
