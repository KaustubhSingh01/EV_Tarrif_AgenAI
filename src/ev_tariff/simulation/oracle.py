"""The best tariff in hindsight: an upper reference for the other policies, never a real option.

The oracle knows the actual demand and how drivers react, but obeys the same price rules as every
other policy. It improves a starting tariff step by step. Each round solves the tariff problem for
the simulator's own slopes and moves every zone towards the answer only as far as its simulated
value improves. Starting from the best compliant policy, it can never end up below it.
"""

from dataclasses import dataclass

import numpy as np

from ev_tariff.data.panel import FloatArray
from ev_tariff.optimization.formulation import TariffProblem, Weights, solve
from ev_tariff.optimization.guardrails import ACCEPTED
from ev_tariff.optimization.rules import Rules, Yesterday
from ev_tariff.simulation.evaluator import Costs, World, operating_value

STEPS = (1.0, 0.6, 0.35, 0.2, 0.1, 0.05, 0.02)
MIN_GAIN = 1e-5  # relative gain below which a zone is finished


class OracleError(RuntimeError):
    """A subproblem of the oracle could not be solved."""


@dataclass(frozen=True)
class OracleResult:
    price: FloatArray
    value: FloatArray  # CNY per zone over the whole window
    rounds: int
    unfinished_zones: int


def perfect_foresight(
    world: World,
    limit: FloatArray,
    costs: Costs,
    rules: Rules,
    yesterday: Yesterday,
    start: FloatArray,
    solver: str,
    time_limit: float,
    max_rounds: int = 40,
) -> OracleResult:
    rules.assert_feasible(yesterday)  # the same check every other policy passes before it is solved
    broken = rules.violations(start, yesterday)
    if broken:
        raise OracleError("The starting tariff breaks a rule: " + "; ".join(broken))

    def value(price: FloatArray) -> FloatArray:
        return np.asarray(operating_value(price, world.demand(price), limit, costs).sum(axis=0))

    price, best = start.copy(), value(start)
    active = np.arange(start.shape[1])
    rounds = 0
    while active.size and rounds < max_rounds:
        rounds += 1
        here, now = world.subset(active), price[:, active]
        hourly_cost = costs.hourly(now)[:, 0]
        problem = TariffProblem(
            scenarios=[here.linearize(now)],
            cost=hourly_cost,
            limit=limit[:, active],
            rules=rules.subset(active),
            yesterday=yesterday.subset(active),
            weights=Weights(costs.peak_charge, costs.overload, tail=0, cvar_level=0, smoothness=0),
            curvature=here.margin_curvature(now, hourly_cost),
        )
        result = solve(problem, solver, time_limit)
        if result.price is None or result.status not in ACCEPTED:
            raise OracleError(f"Round {rounds} ended with solver status {result.status}")
        before, chosen = best[active], np.zeros(active.size)
        for step in STEPS:
            trial = price.copy()
            trial[:, active] = now + step * (result.price - now)
            reached = value(trial)[active]
            better = reached > best[active]
            best[active] = np.where(better, reached, best[active])
            chosen = np.where(better, step, chosen)
        price[:, active] = now + chosen * (result.price - now)
        active = active[best[active] - before > MIN_GAIN * np.abs(before)]
    return OracleResult(price, best, rounds, active.size)
