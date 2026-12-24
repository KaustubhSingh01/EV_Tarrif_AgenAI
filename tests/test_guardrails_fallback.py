import json
import logging
from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest

from ev_tariff.config import Config
from ev_tariff.data.panel import FloatArray
from ev_tariff.elasticity.estimate import DemandResponse
from ev_tariff.optimization.formulation import SolverResult, TariffProblem
from ev_tariff.optimization.guardrails import (
    NOT_SOLVED,
    Decision,
    Solver,
    UnsafeFallbackError,
    publishable_tariff,
    with_solver,
)
from ev_tariff.optimization.policies import (
    DayContext,
    Settings,
    optimized_tariff,
    tariff_problem,
    time_of_use_tariff,
)
from ev_tariff.simulation.window import Window

Decide = Callable[[Solver], Decision]


@pytest.fixture(scope="module")
def context(window: Window) -> DayContext:
    return window.contexts[0]


@pytest.fixture(scope="module")
def problem(
    context: DayContext, settings: Settings, city_config: Config, response: DemandResponse
) -> TariffProblem:
    return tariff_problem(context, settings, city_config.pricing, response, False, 7)


@pytest.fixture(scope="module")
def fallback(context: DayContext) -> FloatArray:
    return time_of_use_tariff(context).price


@pytest.fixture(scope="module")
def decide(context: DayContext, problem: TariffProblem, fallback: FloatArray) -> Decide:
    def run(solver: Solver) -> Decision:
        return publishable_tariff(
            lambda: problem, fallback, context.rules, context.yesterday, solver, "test"
        )

    return run


def assert_fallback(decision: Decision, fallback: FloatArray, reason: str) -> None:
    assert decision.fallback_triggered
    assert decision.reason is not None
    assert reason in decision.reason
    np.testing.assert_array_equal(decision.price, fallback)


def test_good_solution_is_published(decide: Decide, context: DayContext) -> None:
    decision = decide(with_solver("CLARABEL", 60))
    assert (decision.status, decision.fallback_triggered) == ("OPTIMAL", False)
    assert decision.reason is None
    assert decision.solve_seconds > 0
    assert context.rules.violations(decision.price, context.yesterday) == []


def test_solver_exception_uses_the_fallback(
    decide: Decide, fallback: FloatArray, caplog: pytest.LogCaptureFixture
) -> None:
    def broken(_: TariffProblem) -> SolverResult:
        raise RuntimeError("license server is down")

    with caplog.at_level(logging.ERROR):
        decision = decide(broken)
    assert_fallback(decision, fallback, "RuntimeError: license server is down")
    assert decision.status == NOT_SOLVED
    alert = next(record for record in caplog.records if record.message == "fallback_tariff_used")
    assert alert.levelno == logging.ERROR
    assert "license server is down" in json.dumps(alert.__dict__, default=str)


@pytest.mark.parametrize("status", ["INFEASIBLE", "UNBOUNDED", "USER_LIMIT", "SOLVER_ERROR"])
def test_bad_status_uses_the_fallback(decide: Decide, fallback: FloatArray, status: str) -> None:
    """Even if the solver hands over prices, they are ignored when the status is not good."""
    decision = decide(lambda _: SolverResult(fallback * 0.99, status))
    assert_fallback(decision, fallback, f"solver status {status}")


def test_missing_prices_use_the_fallback(decide: Decide, fallback: FloatArray) -> None:
    decision = decide(lambda _: SolverResult(None, "OPTIMAL"))
    assert_fallback(decision, fallback, "no prices")


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda price: price * 1.5, "average cap"),
        (lambda price: price * 0.05, "bounds"),
        (lambda price: np.full_like(price, np.nan), "not finite"),
        (lambda price: price + 3 * (np.arange(24)[:, None] == 9), "ramp"),
    ],
)
def test_wrong_prices_are_caught_even_if_the_solver_says_optimal(
    decide: Decide,
    fallback: FloatArray,
    change: Callable[[FloatArray], FloatArray],
    reason: str,
) -> None:
    decision = decide(lambda _: SolverResult(change(fallback), "OPTIMAL"))
    assert_fallback(decision, fallback, reason)


def test_real_timeout_uses_the_fallback(decide: Decide, fallback: FloatArray) -> None:
    decision = decide(with_solver("CLARABEL", 1e-9))
    assert_fallback(decision, fallback, "USER_LIMIT")


def test_contradictory_rules_use_the_fallback(
    context: DayContext, problem: TariffProblem, fallback: FloatArray
) -> None:
    impossible = replace(context.rules, low=context.rules.high + 1)
    decision = publishable_tariff(
        lambda: replace(problem, rules=impossible),
        fallback,
        context.rules,
        context.yesterday,
        with_solver("CLARABEL", 60),
    )
    assert_fallback(decision, fallback, "InfeasibleRulesError")


def test_problem_with_looser_rules_cannot_publish(
    context: DayContext, problem: TariffProblem, fallback: FloatArray
) -> None:
    """The final check uses the real rules, not the ones inside the problem."""
    looser = replace(problem.rules, cap=problem.rules.high)
    decision = publishable_tariff(
        lambda: replace(problem, rules=looser),
        fallback,
        context.rules,
        context.yesterday,
        with_solver("CLARABEL", 60),
    )
    assert_fallback(decision, fallback, "average cap")


@pytest.mark.parametrize("stochastic", [False, True])
def test_broken_forecast_uses_the_fallback(
    context: DayContext,
    settings: Settings,
    city_config: Config,
    response: DemandResponse,
    fallback: FloatArray,
    stochastic: bool,
) -> None:
    point = context.forecast.point.copy()
    point[5, 0] = np.nan
    damaged = replace(context, forecast=replace(context.forecast, point=point))
    decision = optimized_tariff(damaged, settings, city_config.pricing, response, stochastic, 7)
    assert_fallback(decision, fallback, "Error")


def test_unsafe_fallback_is_never_published(context: DayContext, problem: TariffProblem) -> None:
    with pytest.raises(UnsafeFallbackError, match="bounds"):
        publishable_tariff(
            lambda: problem,
            np.full((24, context.rules.cap.size), 99.0),
            context.rules,
            context.yesterday,
            with_solver("CLARABEL", 60),
        )


def test_fallback_obeys_every_rule_on_every_day(window: Window) -> None:
    for context in window.contexts:
        price = time_of_use_tariff(context).price
        assert context.rules.violations(price, context.yesterday) == []
