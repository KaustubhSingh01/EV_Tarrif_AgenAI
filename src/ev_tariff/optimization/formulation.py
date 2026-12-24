"""The tariff optimizer: one concave quadratic program for all zones.

    maximize   expected margin
             - peak charge x expected daily peak of each zone
             - overload price x expected overload
             - tail price x CVaR of each unit's daily overload
             - smoothness x squared price steps
    subject to the price rules in rules.py

Peaks and overload are evaluated in every demand scenario. A single scenario gives the
point-forecast version of the problem. A unit is a zone or, with grid coupling, a feeder that
serves several zones. A feeder's load differs between scenarios but always reacts to prices as
expected, because the uncertain responses of its zones average out.

A straight demand line can fall below zero when a price more than doubles. That is an error of the
line, not a real limit, so negative demand is penalized instead of forbidden. The optional wish that
the average bill does not rise is penalized in the same way, because the price rules can make it
impossible in a zone whose price was just cut. The problem therefore has a solution whenever the
price rules do.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import cvxpy as cp
import numpy as np
from scipy import sparse

from ev_tariff.data.panel import BoolArray, FloatArray, IntArray
from ev_tariff.optimization.response import Link, Response, check_curvature
from ev_tariff.optimization.rules import HOURS_PER_DAY, Rules, Yesterday

MIN_VOLUME = 1e-3  # kWh per hour
FORBIDDEN = 10.0  # CNY per kWh, far above any tariff: what must not happen but might be unavoidable
TIME_LIMIT_OPTION = {"CLARABEL": "time_limit", "OSQP": "time_limit", "SCS": "time_limit_secs"}


@dataclass(frozen=True)
class Weights:
    peak_charge: float  # CNY per kW of daily peak
    overload: float  # CNY per kWh of expected overload
    tail: float  # extra CNY per kWh of overload in the worst scenarios
    cvar_level: float
    smoothness: float


@dataclass(frozen=True)
class Feeders:
    """Optional limits on groups of zones."""

    members: BoolArray  # feeders by zones
    limit: FloatArray  # kW, one per feeder


@dataclass(frozen=True)
class TariffProblem:
    scenarios: Sequence[Response]  # equally likely, all around the same reference tariff
    cost: FloatArray  # CNY/kWh, one per hour
    limit: FloatArray  # kW, hours by zones
    rules: Rules
    yesterday: Yesterday
    weights: Weights
    feeders: Feeders | None = None
    bill_neutral: bool = False  # keep the volume-weighted average price from rising too
    curvature: Response | None = None  # for the oracle, whose demand curves are not straight

    @property
    def usual_volume(self) -> FloatArray:
        """Expected demand at the reference tariff, used as weights for the average bill."""
        return np.asarray(np.mean([item.base for item in self.scenarios], axis=0))

    def bill_excess(self, price: FloatArray) -> FloatArray:
        """Rise of the volume-weighted average price, per day and zone."""
        change = price - self.scenarios[0].reference
        shape = (-1, HOURS_PER_DAY, price.shape[1])
        volume = np.maximum(self.usual_volume, MIN_VOLUME).reshape(shape)
        return np.asarray((volume * change.reshape(shape)).sum(axis=1) / volume.sum(axis=1))


@dataclass(frozen=True)
class SolverResult:
    price: FloatArray | None
    status: str


def mean_response(scenarios: Sequence[Response]) -> Response:
    """Expected margin only needs average slopes, because margin is linear in them."""
    first = scenarios[0]
    if any(not np.array_equal(item.reference, first.reference) for item in scenarios):
        raise ValueError("All scenarios must share one reference tariff")
    return Response(
        base=np.mean([item.base for item in scenarios], axis=0),
        reference=first.reference,
        own=np.mean([item.own for item in scenarios], axis=0),
        links=tuple(
            Link(
                forward=np.mean([item.links[index].forward for item in scenarios], axis=0),
                backward=np.mean([item.links[index].backward for item in scenarios], axis=0),
            )
            for index in range(len(first.links))
        ),
    )


def _difference(hours: int, zones: int, distance: int) -> sparse.csr_matrix:
    """Rows of price[t] - price[t + distance] on prices flattened hour by hour."""
    size = (hours - distance) * zones
    first = sparse.eye(size, hours * zones, format="csr")
    second = sparse.eye(size, hours * zones, k=distance * zones, format="csr")
    return first - second


def _curvature_rows(response: Response) -> sparse.csr_matrix:
    """L such that x'Bx = -||Lx||^2. Such an L exists because own slopes outweigh the links."""
    hours, zones = response.shape
    spare = np.sqrt(np.maximum(-response.own - response.shift_total(), 0.0))
    rows = [sparse.diags(spare.ravel())]
    for distance, link in enumerate(response.links, start=1):
        strength = sparse.diags(np.sqrt(link.mean[:-distance].ravel()))
        rows.append(strength @ _difference(hours, zones, distance))
    return sparse.vstack(rows, format="csr")


def objective(problem: TariffProblem, price: FloatArray) -> float:
    """The value being maximized, in CNY, computed in NumPy independently of the solver."""
    weights, hours = problem.weights, price.shape[0]
    days = hours // HOURS_PER_DAY
    demand = np.array([item.demand(price) for item in problem.scenarios])
    margin = ((price - problem.cost[:, None]) * demand).sum() / len(demand)
    by_day = demand.reshape(len(demand), days, HOURS_PER_DAY, -1)
    peak = by_day.max(axis=2).sum() / len(demand)
    over = np.maximum(demand - problem.limit, 0).reshape(by_day.shape).sum(axis=2)
    expected = mean_response(problem.scenarios)
    if problem.feeders is not None:
        change = expected.demand(price) - expected.base
        load = np.array([item.base + change for item in problem.scenarios])
        load = load.reshape(by_day.shape) @ problem.feeders.members.T.astype(np.float64)
        feeder_over = np.maximum(load - problem.feeders.limit, 0).sum(axis=2)
        over = np.concatenate([over, feeder_over], axis=-1)
    volume = expected.base.mean(axis=0)
    bill_rise = 0.0
    if problem.bill_neutral:
        bill_rise = (HOURS_PER_DAY * volume * problem.bill_excess(price).clip(min=0)).sum()
    steps = np.diff(price, axis=0, prepend=problem.yesterday.last_price[None])
    return float(
        margin
        - weights.peak_charge * peak
        - weights.overload * over.sum() / len(demand)
        - weights.tail * cvar(over, weights.cvar_level).sum()
        - FORBIDDEN * np.maximum(-demand, 0).sum() / len(demand)
        - FORBIDDEN * bill_rise
        - weights.smoothness * (volume * steps**2).sum()
    )


def cvar(losses: FloatArray, level: float) -> FloatArray:
    """Mean of the worst (1 - level) share of equally likely scenarios, along the first axis."""
    worst = np.sort(losses, axis=0)[::-1]
    size = (1 - level) * len(losses)
    share = np.clip(size - np.arange(len(losses)), 0, 1).reshape(-1, *[1] * (losses.ndim - 1))
    return np.asarray((share * worst).sum(axis=0) / size)


@dataclass(frozen=True)
class _Loads:
    """Load above the limit for every scenario, hour and unit that could exceed it."""

    excess: cp.Expression  # relative to the unit's volume
    scenario: IntArray
    unit_and_day: IntArray
    worth: FloatArray  # the unit's volume on the scale of the objective


def _overload_cost(
    loads: _Loads, count: int, weights: Weights
) -> tuple[cp.Expression, list[cp.Constraint]]:
    """Price of expected overload plus the CVaR of each unit's daily overload."""
    rows = loads.scenario.size
    over = cp.Variable(rows, nonneg=True)
    constraints = [over >= loads.excess]
    cost = weights.overload / count * (loads.worth @ over)
    if weights.tail > 0:
        units, position = np.unique(loads.unit_and_day, return_inverse=True)
        cells = count * units.size
        cell = loads.scenario * units.size + position
        daily = sparse.csr_matrix((np.ones(rows), (cell, np.arange(rows))), shape=(cells, rows))
        threshold = cp.Variable(units.size, nonneg=True)
        beyond = cp.Variable(cells, nonneg=True)
        repeat = sparse.vstack([sparse.eye(units.size)] * count, format="csr")
        constraints.append(beyond >= daily @ over - repeat @ threshold)
        worth = np.zeros(units.size)
        worth[position] = weights.tail * loads.worth
        in_tail = (1 - weights.cvar_level) * count
        cost += worth @ threshold + np.tile(worth, count) @ beyond / in_tail
    return cost, constraints


def _bill_weights(volume: FloatArray, days: int) -> sparse.csr_matrix:
    """Turns hourly prices into one average per day and zone, weighted with the usual volume."""
    zones = volume.shape[1]
    by_day = volume.reshape(days, HOURS_PER_DAY, zones)
    share = (by_day / by_day.sum(axis=1, keepdims=True)).ravel()
    add_up = sparse.kron(np.ones((1, HOURS_PER_DAY)), sparse.eye(zones))
    return sparse.kron(sparse.eye(days), add_up, format="csr") @ sparse.diags(share)


def build(problem: TariffProblem, prune: bool = True) -> tuple[cp.Problem, cp.Variable]:
    """Assemble the program. `prune` drops demand rows that can never matter within the bounds."""
    expected = mean_response(problem.scenarios)
    check_curvature(problem.curvature or expected)
    hours, zones = expected.shape
    days, size = hours // HOURS_PER_DAY, hours * zones
    rules, yesterday, weights = problem.rules, problem.yesterday, problem.weights
    reference = expected.reference.ravel()
    # Zones differ in size by a factor of 10,000, so peaks and overload are solved relative to the
    # unit's own volume. Without feeders the zones do not interact, and any positive weight per zone
    # gives the same tariff. Equal weights are faster and keep small zones as exact as large ones.
    volume = np.maximum(expected.base.mean(axis=0), MIN_VOLUME)
    scale = volume if problem.feeders is None else np.full(zones, volume.mean())
    per_cell = np.tile(scale, hours)
    low, high = np.tile(rules.low, hours), np.tile(rules.high, hours)

    price = cp.Variable(size, name="price")
    change = price - reference

    # Expected margin around the reference tariff: a linear part and a sum of squares.
    unit_margin = (expected.reference - problem.cost[:, None]).ravel()
    slope = expected.base.ravel() + expected.operator().T @ unit_margin
    curvature = _curvature_rows(problem.curvature or expected)
    curvature = sparse.diags(1 / np.sqrt(np.resize(scale, curvature.shape[0]))) @ curvature
    value = (slope / per_cell) @ change - cp.sum_squares(curvature @ change)

    # Hourly steps, the first one from yesterday's last price.
    steps = sparse.eye(size, format="csr") - sparse.eye(size, k=-zones, format="csr")
    start = np.concatenate([yesterday.last_price, np.zeros(size - zones)])
    ramp = np.tile(rules.ramp, hours)
    step = steps @ price - start
    if weights.smoothness > 0:
        strength = np.sqrt(weights.smoothness * np.tile(volume, hours) / per_cell)
        value -= cp.sum_squares(sparse.diags(strength) @ step)

    # Daily averages: the fairness cap and the day-over-day limit.
    in_day = sparse.kron(np.ones((1, HOURS_PER_DAY)) / HOURS_PER_DAY, sparse.eye(zones))
    average = sparse.kron(sparse.eye(days), in_day, format="csr") @ price
    lowest, highest = rules.mean_range(yesterday)
    constraints = [
        price >= low,
        price <= high,
        step <= ramp,
        step >= -ramp,
        average <= np.tile(rules.cap, days),
        average[:zones] >= lowest,
        average[:zones] <= highest,
    ]
    if days > 1:
        shift = np.tile(rules.day_shift, days - 1)
        constraints += [cp.abs(average[zones:] - average[:-zones]) <= shift]
    if problem.bill_neutral:
        rise = cp.Variable(days * zones, nonneg=True, name="bill_rise")  # CNY per kWh
        weighted = _bill_weights(np.maximum(expected.base, MIN_VOLUME), days)
        constraints.append(rise >= weighted @ change)
        value -= FORBIDDEN * HOURS_PER_DAY * (np.tile(volume / scale, days) @ rise)

    # Demand in every scenario, with its range over all prices inside the bounds.
    count = len(problem.scenarios)
    slopes = sparse.vstack([item.operator() for item in problem.scenarios], format="csr")
    base = np.concatenate([item.base.ravel() for item in problem.scenarios])
    rising, falling = slopes.maximum(0), slopes.minimum(0)
    largest = base + rising @ (high - reference) + falling @ (low - reference)
    smallest = base + rising @ (low - reference) + falling @ (high - reference)

    def relative_demand(rows: IntArray) -> cp.Expression:
        inverse = sparse.diags(1 / volume[rows % zones])
        return (inverse @ slopes[rows]) @ change + base[rows] / volume[rows % zones]

    # Peak charge: the peak is at least the demand of every hour that could be the largest.
    if weights.peak_charge > 0:
        day_of_row = np.arange(count * size) // (HOURS_PER_DAY * zones)  # goes on over scenarios
        peak_index = day_of_row * zones + np.arange(count * size) % zones
        sure = np.full(count * days * zones, -np.inf)
        np.maximum.at(sure, peak_index, smallest)
        # ">=" keeps at least one row per peak, or the peak variable would be unbounded.
        rows = np.flatnonzero(largest >= sure[peak_index]) if prune else np.arange(count * size)
        peak = cp.Variable(sure.size, name="peak")  # as a multiple of the zone's volume
        constraints.append(peak[peak_index[rows]] >= relative_demand(rows))
        value -= weights.peak_charge / count * (np.tile(volume / scale, count * days) @ peak)

    # Overload of zones, and of feeders if there are any.
    overloads = []
    limit = np.tile(problem.limit.ravel(), count)
    rows = np.flatnonzero(largest > limit) if prune else np.arange(count * size)
    if rows.size:
        zone, hour = rows % zones, rows // zones
        overloads.append(
            _Loads(
                excess=relative_demand(rows) - limit[rows] / volume[zone],
                scenario=hour // hours,
                unit_and_day=hour % hours // HOURS_PER_DAY * zones + zone,
                worth=(volume / scale)[zone],
            )
        )
    if problem.feeders is not None:
        members = sparse.csr_matrix(problem.feeders.members.astype(np.float64))
        feeders = members.shape[0]
        volume_of = np.asarray(members @ volume)
        gather = sparse.kron(sparse.eye(hours), sparse.diags(1 / volume_of) @ members, format="csr")
        reaction = gather @ expected.operator()
        response = cp.Variable(hours * feeders, name="feeder_response")
        constraints.append(response == reaction @ change)
        load = np.concatenate([gather @ item.base.ravel() for item in problem.scenarios])
        room = np.tile(problem.feeders.limit / volume_of, count * hours)
        reach = reaction.maximum(0) @ (high - reference) + reaction.minimum(0) @ (low - reference)
        rows = np.arange(load.size)
        if prune:
            rows = np.flatnonzero(load + np.tile(reach, count) > room)
        if rows.size:
            feeder, hour = rows % feeders, rows // feeders
            overloads.append(
                _Loads(
                    excess=load[rows] - room[rows] + response[rows % (hours * feeders)],
                    scenario=hour // hours,
                    unit_and_day=hour % hours // HOURS_PER_DAY * feeders + feeder,
                    worth=volume_of[feeder] / scale[0],
                )
            )
    if max(weights.overload, weights.tail) > 0:
        for loads in overloads:
            cost, extra = _overload_cost(loads, count, weights)
            value -= cost
            constraints += extra

    rows = np.flatnonzero(smallest < 0) if prune else np.arange(count * size)
    if rows.size:
        missing = cp.Variable(rows.size, nonneg=True, name="missing")  # demand below zero
        constraints.append(relative_demand(rows) + missing >= 0)
        value -= FORBIDDEN / count * ((volume / scale)[rows % zones] @ missing)

    program = cp.Problem(cp.Maximize(value), constraints)
    if not program.is_dcp():
        raise ValueError("The tariff problem is not a disciplined convex program")
    return program, price


def solve(
    problem: TariffProblem,
    solver: str,
    time_limit: float,
    prune: bool = True,
    max_iterations: int | None = None,
) -> SolverResult:
    """Solve and return whatever the solver reports. Judging the result is guardrails.py's job."""
    program, price = build(problem, prune)
    options: dict[str, float] = {TIME_LIMIT_OPTION[solver]: time_limit}
    if max_iterations is not None:
        options["max_iter"] = max_iterations
    program.solve(solver=solver, **options)
    values = None if price.value is None else np.asarray(price.value, dtype=np.float64)
    return SolverResult(
        price=None if values is None else values.reshape(problem.scenarios[0].shape),
        status=str(program.status).upper(),
    )
