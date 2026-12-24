"""Seven pricing policies on the same unseen days, judged by the independent simulator.

The optimizer's settings are chosen on the tuning days. The holdout days are priced afterwards, one
day at a time, with only the forecasts and prices known at each midnight.

Results come from two kinds of simulated truth. The central case gives every zone the middle of the
elasticity band. The random worlds draw a different elasticity for every zone and add noise, so the
optimizer cannot know how drivers will react.
"""

import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from typing import Any, Protocol

import numpy as np
import pandas as pd

from ev_tariff.config import Config, PricingConfig
from ev_tariff.data.panel import CityPanel, FloatArray
from ev_tariff.elasticity.estimate import DemandResponse
from ev_tariff.logging_utils import get_logger, log_event
from ev_tariff.optimization.formulation import Feeders, build, mean_response, objective
from ev_tariff.optimization.guardrails import Decision, with_solver
from ev_tariff.optimization.limits import feeder_limits
from ev_tariff.optimization.policies import (
    Fairness,
    Settings,
    flat_tariff,
    optimized_tariff,
    tariff_problem,
    time_of_use_tariff,
)
from ev_tariff.optimization.response import smallest_curvature
from ev_tariff.optimization.rules import Rules
from ev_tariff.simulation.evaluator import Costs, World, hourly_profile
from ev_tariff.simulation.judge import Judge, compare, hourly_costs
from ev_tariff.simulation.oracle import OracleResult, perfect_foresight
from ev_tariff.simulation.window import ForecastArchive, Window, build_window, roll, tariff

HISTORICAL, FLAT, AT_CAP = "historical_actual", "flat_reference", "flat_at_cap"
TIME_OF_USE, POINT, STOCHASTIC = "tou_heuristic", "point_qp", "stochastic_cvar_qp"
ORACLE = "oracle_perfect_foresight"
CONTROLS = (HISTORICAL, AT_CAP)  # shown for reference, not bound by the price rules
MAX_VALUE_LOSS = 0.005  # share of operating value we give up for smoother or safer tariffs
OSQP_ITERATIONS = 4000  # its own default. A time limit would make the result depend on the machine

logger = get_logger("benchmark")


class Task[T](Protocol):
    def run(self) -> T: ...


@dataclass(frozen=True)
class PricingTask:
    """Price a whole window with one configuration of the optimizer."""

    window: Window
    pricing: PricingConfig
    response: DemandResponse
    seed: int
    settings: Settings
    stochastic: bool = True

    def run(self) -> list[Decision]:
        return roll(
            self.window,
            lambda context: optimized_tariff(
                context, self.settings, self.pricing, self.response, self.stochastic, self.seed
            ),
        )


@dataclass(frozen=True)
class OracleTask:
    window: Window
    pricing: PricingConfig
    world: World
    costs: Costs
    start: FloatArray

    def run(self) -> OracleResult:
        return perfect_foresight(
            self.world,
            self.window.limit,
            self.costs,
            self.window.rules,
            self.window.start,
            self.start,
            self.pricing.optimizer.solver,
            self.pricing.optimizer.time_limit_seconds,
        )


def _run[T](name: str, task: Task[T]) -> tuple[str, T, float]:
    started = time.perf_counter()
    result = task.run()
    return name, result, time.perf_counter() - started


def run_all[T](tasks: Mapping[str, Task[T]], workers: int) -> dict[str, T]:
    """Run independent tasks, in separate processes if there is more than one worker."""
    done: dict[str, T] = {}

    def keep(outcome: tuple[str, T, float]) -> None:
        name, done[name], seconds = outcome
        log_event(logger, "run_done", run=name, seconds=round(seconds, 1))

    if workers == 1:
        for name, task in tasks.items():
            keep(_run(name, task))
        return done
    with ProcessPoolExecutor(workers) as pool:
        waiting = [pool.submit(_run, name, task) for name, task in tasks.items()]
        try:
            for finished in as_completed(waiting):
                keep(finished.result())
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise
    return {name: done[name] for name in tasks}


def violations(price: FloatArray, window: Window, rules: Rules | None = None) -> list[str]:
    return (rules or window.rules).violations(price, window.start)


def _solver_summary(decisions: Sequence[Decision]) -> dict[str, Any]:
    statuses = [decision.status for decision in decisions]
    return {
        "statuses": {status: statuses.count(status) for status in sorted(set(statuses))},
        "fallbacks": sum(decision.fallback_triggered for decision in decisions),
        "reasons": [decision.reason for decision in decisions if decision.reason],
    }


def _seconds(decisions: Sequence[Decision]) -> dict[str, float]:
    seconds = [decision.solve_seconds for decision in decisions]
    return {
        "p50": float(np.quantile(seconds, 0.5)),
        "p95": float(np.quantile(seconds, 0.95)),
        "max": max(seconds),
    }


def _strongest_affordable(grid: Sequence[float], values: Sequence[float]) -> float:
    """Largest setting whose operating value is within MAX_VALUE_LOSS of the best."""
    enough = max(values) - MAX_VALUE_LOSS * abs(max(values))
    return max(setting for setting, value in zip(grid, values, strict=True) if value >= enough)


def tune(
    window: Window, response: DemandResponse, config: Config, workers: int
) -> tuple[dict[str, Any], float, float]:
    """Choose smoothness, then risk weight, on the tuning days."""
    pricing, simulation = config.pricing, config.pricing.simulation
    judge = Judge(window, hourly_costs(pricing), response)
    worlds = judge.random_worlds(simulation.tuning_worlds, simulation.noise, config.seed)

    def scores(settings: Sequence[Settings], stochastic: bool) -> list[dict[str, float]]:
        tasks = {
            str(index): PricingTask(window, pricing, response, config.seed, item, stochastic)
            for index, item in enumerate(settings)
        }
        rows = []
        for item, decisions in zip(settings, run_all(tasks, workers).values(), strict=True):
            price = tariff(decisions)
            totals = judge.daily(price, worlds)
            value = totals["operating_value"].sum(axis=1)
            rows.append(
                {
                    "smoothness": item.smoothness,
                    "risk_weight": item.risk_weight,
                    "operating_value_cny": float(value.mean()),
                    "operating_value_p05_cny": float(np.quantile(value, 0.05)),
                    "overload_p95_kwh": float(np.quantile(totals["overload"].sum(axis=1), 0.95)),
                    "mean_hourly_step": judge.outcome(price)["mean_hourly_step"],
                    "fallbacks": sum(decision.fallback_triggered for decision in decisions),
                }
            )
        return rows

    by_smoothness = scores([Settings(0.0, item) for item in simulation.smoothness_grid], False)
    smoothness = _strongest_affordable(
        simulation.smoothness_grid, [row["operating_value_cny"] for row in by_smoothness]
    )
    by_risk = scores([Settings(item, smoothness) for item in simulation.risk_grid], True)
    risk = _strongest_affordable(
        simulation.risk_grid, [row["operating_value_cny"] for row in by_risk]
    )
    report = {
        "days": [context.day for context in window.contexts],
        "worlds": simulation.tuning_worlds,
        "rule": f"largest weight that costs at most {MAX_VALUE_LOSS:.1%} of operating value",
        "smoothness_with_point_qp": by_smoothness,
        "risk_weight_with_stochastic_qp": by_risk,
        "chosen": {"smoothness": smoothness, "risk_weight": risk},
    }
    return report, smoothness, risk


def _solver_checks(
    window: Window, response: DemandResponse, config: Config, settings: Settings
) -> tuple[dict[str, Any], dict[str, Any]]:
    """First day only: CLARABEL against OSQP, and feeders that can never bind against none."""
    pricing, first = config.pricing, window.contexts[0]
    limit = pricing.optimizer.time_limit_seconds
    checks: dict[str, Any] = {}
    seconds: dict[str, Any] = {}
    prices = {}
    everyone = np.ones((1, window.actual.shape[1]), dtype=bool)
    unlimited = replace(settings, feeders=Feeders(everyone, np.array([1e12])))
    clarabel = with_solver("CLARABEL", limit)
    osqp = with_solver("OSQP", limit, OSQP_ITERATIONS)
    for label, chosen, stochastic, solver in (
        ("point_qp clarabel", settings, False, clarabel),
        ("point_qp osqp", settings, False, osqp),
        ("stochastic_cvar_qp clarabel", settings, True, clarabel),
        ("stochastic_cvar_qp osqp", settings, True, osqp),
        ("unlimited feeder clarabel", unlimited, True, clarabel),
    ):
        problem = tariff_problem(first, chosen, pricing, response, stochastic, config.seed)
        started = time.perf_counter()
        result = solver(problem)
        seconds[label] = time.perf_counter() - started
        prices[label] = result.price
        broken = (
            ["no prices"] if result.price is None else violations(result.price, _only(window, 1))
        )
        checks[label] = {
            "status": result.status,
            "violations": broken,
            "objective_cny": (None if result.price is None else objective(problem, result.price)),
        }
    with_feeder, without = (
        prices["unlimited feeder clarabel"],
        prices["stochastic_cvar_qp clarabel"],
    )
    if with_feeder is not None and without is not None:
        checks["largest_price_gap_with_unlimited_feeder"] = float(
            np.abs(with_feeder - without).max()
        )
    return checks, seconds


def _only(window: Window, days: int) -> Window:
    hours = 24 * days
    return Window(window.contexts[:days], window.actual[:hours], window.posted[:hours])


def _best_of(prices: Mapping[str, FloatArray], judge: Judge, world: World) -> FloatArray:
    """For every zone, the tariff that earns the most. Rules hold per zone, so the mix is valid."""
    names = list(prices)
    value = np.array([judge.value(prices[name], world).sum(axis=0) for name in names])
    best = value.argmax(axis=0)
    return np.stack([prices[name] for name in names])[best, :, np.arange(best.size)].T


def _feeder_overload(price: FloatArray, judge: Judge, feeders: Feeders) -> float:
    demand = judge.central_world().demand(price)
    load = demand @ feeders.members.T.astype(np.float64)
    return float(np.maximum(load - feeders.limit, 0).sum())


@dataclass(frozen=True)
class Benchmark:
    report: dict[str, Any]
    pareto: pd.DataFrame
    tariffs: pd.DataFrame  # price and simulated demand of every policy in the central case


def run_benchmark(
    panel: CityPanel,
    archive: ForecastArchive,
    response: DemandResponse,
    config: Config,
    workers: int = 1,
) -> Benchmark:
    pricing, simulation = config.pricing, config.pricing.simulation
    first_day = config.forecast.holdout[0]
    tuning, smoothness, risk = tune(
        build_window(panel.before(first_day), archive, simulation.tuning_days, pricing),
        response,
        config,
        workers,
    )
    settings = Settings.deployed(pricing)
    window = build_window(panel, archive, config.forecast.holdout, pricing)
    judge = Judge(window, hourly_costs(pricing), response)
    feeders = feeder_limits(
        panel.before(first_day), pricing.limits.feeders, pricing.limits.grid_share_of_peak
    )
    grids = {
        share: build_window(panel, archive, config.forecast.holdout, pricing, share)
        for share in simulation.grid_shares
    }

    # Every optimizer run on the holdout. Each prices all days in order.
    def task(chosen: Settings, on: Window = window, stochastic: bool = True) -> PricingTask:
        return PricingTask(on, pricing, response, config.seed, chosen, stochastic)

    frontier = {
        (peak, tail): replace(settings, peak_multiplier=peak, risk_weight=tail)
        for peak in simulation.peak_multipliers
        for tail in simulation.risk_grid
    }
    cost_names = [name for name in pricing.costs.energy_per_kwh if name != "base"]
    kinds: tuple[Fairness, ...] = ("none", "average", "average and bill")
    fairness = {kind: replace(settings, fairness=kind) for kind in kinds}
    tasks = {
        "coupled": task(replace(settings, feeders=feeders)),  # the slowest run starts first
        STOCHASTIC: task(settings),
        POINT: task(settings, stochastic=False),
        **{f"fairness {kind}": task(item) for kind, item in fairness.items() if item != settings},
        **{f"cost {name}": task(replace(settings, cost_scenario=name)) for name in cost_names},
        **{f"grid {share}": task(settings, on=grids[share]) for share in grids},
        **{f"pareto {key}": task(item) for key, item in frontier.items() if item != settings},
    }
    runs = run_all(tasks, workers)
    price_of = {name: tariff(decisions) for name, decisions in runs.items()}

    hours = len(window.actual)
    compliant = {
        FLAT: tariff(roll(window, flat_tariff)),
        TIME_OF_USE: tariff(roll(window, time_of_use_tariff)),
        POINT: price_of[POINT],
        STOCHASTIC: price_of[STOCHASTIC],
    }
    controls = {HISTORICAL: window.posted, AT_CAP: np.tile(window.rules.high, (hours, 1))}

    # The oracle in the central case, from two different starts, and in every stress case.
    central = judge.central_world()
    stress = {own: judge.central_world(own) for own in simulation.stress_own_elasticity}

    def oracle(world: World, start: FloatArray) -> OracleTask:
        return OracleTask(window, pricing, world, judge.costs, start)

    oracles = run_all(
        {
            "best policy": oracle(central, _best_of(compliant, judge, central)),
            "flat": oracle(central, compliant[FLAT]),
            **{str(own): oracle(w, _best_of(compliant, judge, w)) for own, w in stress.items()},
        },
        workers,
    )
    starts = {name: oracles[name].price for name in ("best policy", "flat")}
    compliant[ORACLE] = _best_of(starts, judge, central)
    prices = controls | compliant

    outcomes = {name: judge.outcome(price) for name, price in prices.items()}
    broken = {name: violations(price, window) for name, price in prices.items()}
    best = outcomes[ORACLE]["operating_value_cny"]
    regret = {name: best - row["operating_value_cny"] for name, row in outcomes.items()}
    policies: dict[str, dict[str, Any]] = {
        name: {
            **row,
            **{
                f"{metric}_vs_{reference}_pct": 100
                * (row[f"{metric}_cny"] / outcomes[reference][f"{metric}_cny"] - 1)
                for metric in ("operating_value", "margin")
                for reference in (HISTORICAL, FLAT)
            },
            "regret_cny": regret[name],
            "share_of_possible_gain": 1 - regret[name] / regret[HISTORICAL],
            "rule_violations": broken[name],
            "limits_in_use": (
                window.rules.in_use(prices[name], window.start) if name in compliant else None
            ),
            "solver": _solver_summary(runs[name]) if name in runs else None,
        }
        for name, row in outcomes.items()
    }

    def sweep(on: Judge, optimized: str) -> dict[str, dict[str, float]]:
        shown = {name: prices[name] for name in (HISTORICAL, FLAT, TIME_OF_USE)}
        shown[STOCHASTIC] = price_of[optimized]
        return {name: on.outcome(price) for name, price in shown.items()}

    problems = [
        tariff_problem(context, settings, pricing, response, True, config.seed)
        for context in window.contexts
    ]
    curvature = min(smallest_curvature(mean_response(item.scenarios)) for item in problems)
    checks, check_seconds = _solver_checks(window, response, config, settings)
    pareto = pd.DataFrame(
        [
            {"peak_multiplier": peak, "risk_weight": tail, "deployed": item == settings}
            | judge.outcome(price_of[STOCHASTIC if item == settings else f"pareto {(peak, tail)}"])
            for (peak, tail), item in frontier.items()
        ]
    )
    summaries = {name: _solver_summary(decisions) for name, decisions in runs.items()}
    gate = {
        "follows_convex_programming_rules": all(build(item)[0].is_dcp() for item in problems),
        "curvature_is_concave": curvature >= -1e-9,
        "rules_hold_for_every_policy": not any(broken[name] for name in compliant),
        "no_fallback_needed": not any(item["fallbacks"] for item in summaries.values()),
        "oracle_is_an_upper_bound": all(regret[name] >= 0 for name in compliant),
        "settings_match_tuning": (settings.smoothness, settings.risk_weight) == (smoothness, risk),
    }
    report = {
        "days": [context.day for context in window.contexts],
        "zones": panel.n_zones,
        "assumed": {
            "costs": pricing.costs.model_dump(mode="json"),
            "limits": pricing.limits.model_dump(mode="json"),
            "demand_response": asdict(response),
            "note": "Costs, grid limits and driver behaviour are assumptions, not measurements.",
        },
        "tuning": tuning,
        "settings": {
            "smoothness": settings.smoothness,
            "risk_weight": settings.risk_weight,
            "fairness": settings.fairness,
        },
        "policies": policies,
        "hourly": {
            name: hourly_profile(price, central.demand(price)) for name, price in prices.items()
        },
        "random_worlds": compare(
            judge,
            prices,
            (HISTORICAL, FLAT, POINT),
            simulation.noise,
            simulation.worlds,
            config.seed,
        ),
        "stress_own_elasticity": {
            str(own): {name: judge.outcome(price, world) for name, price in prices.items()}
            | {ORACLE: judge.outcome(oracles[str(own)].price, world)}
            for own, world in stress.items()
        },
        "cost_scenarios": {
            name: sweep(Judge(window, hourly_costs(pricing, name), response), run)
            for name, run in [("base", STOCHASTIC), *((n, f"cost {n}") for n in cost_names)]
        },
        "grid_limits": {
            str(share): sweep(Judge(on, judge.costs, response), run)
            for share, on, run in [
                (pricing.limits.grid_share_of_peak, window, STOCHASTIC),
                *((share, grids[share], f"grid {share}") for share in grids),
            ]
        },
        "fairness": {
            kind: judge.outcome(price_of[STOCHASTIC if item == settings else f"fairness {kind}"])
            for kind, item in fairness.items()
        },
        "grid_coupling": {
            name: judge.outcome(price_of[run])
            | {"feeder_overload_kwh": _feeder_overload(price_of[run], judge, feeders)}
            for name, run in (("separate zones", STOCHASTIC), ("coupled", "coupled"))
        },
        "oracle": {
            name: {
                "operating_value_cny": float(result.value.sum()),
                "rounds": result.rounds,
                "unfinished_zones": result.unfinished_zones,
            }
            for name, result in oracles.items()
        },
        "solver": {
            "smallest_curvature": curvature,
            "first_day": checks,
            "runs": summaries,
        },
        "timing": {
            "parallel_processes": workers,
            "seconds_per_day": {name: _seconds(decisions) for name, decisions in runs.items()},
            "first_day_alone": check_seconds,
        },
        "gate": gate | {"passed": all(gate.values())},
    }
    stamps = panel.between(*config.forecast.holdout).timestamps
    tariffs = pd.concat(
        pd.DataFrame(
            {
                "timestamp": np.repeat(stamps.to_numpy(), panel.n_zones),
                "zone_id": np.tile(panel.zone_ids, hours),
                "policy": name,
                "price": price.ravel(),
                "demand_kwh": central.demand(price).ravel(),
                "limit_kw": window.limit.ravel(),
            }
        )
        for name, price in prices.items()
    )
    return Benchmark(report, pareto, tariffs.reset_index(drop=True))
