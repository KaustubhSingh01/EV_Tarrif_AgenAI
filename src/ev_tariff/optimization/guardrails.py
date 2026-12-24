"""Nothing is published unless it passes here.

The fallback tariff is built and checked before the solver starts. The solver's answer is used only
if its status is acceptable and a separate NumPy check finds no broken rule. In every other case the
reason is logged and the fallback is published.
"""

import logging
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass

from ev_tariff.data.panel import FloatArray
from ev_tariff.logging_utils import get_logger, log_event
from ev_tariff.optimization.formulation import SolverResult, TariffProblem, solve
from ev_tariff.optimization.rules import Rules, Yesterday

ACCEPTED = ("OPTIMAL", "OPTIMAL_INACCURATE")
NOT_SOLVED = "NOT_SOLVED"

logger = get_logger("guardrails")

Solver = Callable[[TariffProblem], SolverResult]


@dataclass(frozen=True)
class Decision:
    price: FloatArray
    status: str
    fallback_triggered: bool
    reason: str | None
    solve_seconds: float


class UnsafeFallbackError(RuntimeError):
    """The fallback tariff breaks a rule, so there is nothing safe to publish."""


def with_solver(name: str, time_limit: float, max_iterations: int | None = None) -> Solver:
    def run(problem: TariffProblem) -> SolverResult:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # the status is checked explicitly
            return solve(problem, name, time_limit, max_iterations=max_iterations)

    return run


def checked(price: FloatArray, rules: Rules, yesterday: Yesterday) -> FloatArray:
    broken = rules.violations(price, yesterday)
    if broken:
        raise UnsafeFallbackError("; ".join(broken))
    return price


def publishable_tariff(
    make_problem: Callable[[], TariffProblem],
    fallback: FloatArray,
    rules: Rules,
    yesterday: Yesterday,
    solver: Solver,
    label: str = "",
) -> Decision:
    """Solve the problem and return its tariff if it is safe, otherwise the fallback.

    Building the problem is covered too, so a broken forecast also ends in the fallback. `rules` are
    the real price rules. They are passed separately, so a mistake inside the problem cannot loosen
    the final check.
    """
    checked(fallback, rules, yesterday)
    started = time.perf_counter()
    status, reason, price = NOT_SOLVED, None, None
    try:
        problem = make_problem()
        problem.rules.assert_feasible(problem.yesterday)
        result = solver(problem)
        status, price = result.status, result.price
    except Exception as error:  # noqa: BLE001 - kept as the reason, logged below, never hidden
        reason = f"{type(error).__name__}: {error}"
    seconds = time.perf_counter() - started
    if reason is None and status not in ACCEPTED:
        reason = f"solver status {status}"
    if reason is None and price is None:
        reason = "the solver returned no prices"
    if reason is None and price is not None:
        reason = "; ".join(rules.violations(price, yesterday)) or None
    if reason is None and price is not None:
        return Decision(price, status, False, None, seconds)
    log_event(
        logger,
        "fallback_tariff_used",
        logging.ERROR,
        label=label,
        reason=reason,
        solver_status=status,
        seconds=round(seconds, 3),
    )
    return Decision(fallback, status, True, reason, seconds)
