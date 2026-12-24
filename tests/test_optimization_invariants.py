from collections.abc import Callable
from dataclasses import fields, replace

import cvxpy as cp
import numpy as np
import pytest

from ev_tariff.config import Config, CostsConfig
from ev_tariff.data.panel import CityPanel, FloatArray
from ev_tariff.elasticity.estimate import DemandResponse
from ev_tariff.optimization.formulation import (
    Feeders,
    TariffProblem,
    build,
    cvar,
    objective,
    solve,
)
from ev_tariff.optimization.limits import feeder_limits, neighbourhoods
from ev_tariff.optimization.policies import (
    DayContext,
    Settings,
    flat_tariff,
    optimized_tariff,
    tariff_problem,
    time_of_use_tariff,
)
from ev_tariff.optimization.response import (
    MAX_SHIFT_SHARE,
    CurvatureError,
    Link,
    Response,
    affine_response,
    check_curvature,
    logarithmic_mean,
)
from ev_tariff.optimization.robust import demand_scenarios
from ev_tariff.optimization.rules import InfeasibleRulesError, Rules, Yesterday, fit_to_rules
from ev_tariff.simulation.window import Window, build_window, roll, tariff
from tests.synthetic import naive_archive

MakeProblem = Callable[..., TariffProblem]


@pytest.fixture(scope="module")
def make(city_config: Config, response: DemandResponse, settings: Settings) -> MakeProblem:
    def problem(
        context: DayContext, stochastic: bool = True, chosen: Settings = settings
    ) -> TariffProblem:
        return tariff_problem(context, chosen, city_config.pricing, response, stochastic, 7)

    return problem


def solved(problem: TariffProblem, prune: bool = True) -> FloatArray:
    result = solve(problem, "CLARABEL", 60, prune)
    assert result.status == "OPTIMAL"
    assert result.price is not None
    return result.price


def random_response(rng: np.random.Generator) -> Response:
    base = rng.gamma(1.0, 80.0, size=(24, 6))
    base[rng.random(base.shape) < 0.1] = 0.0
    reference = rng.uniform(0.3, 1.8, size=base.shape)
    own, cross = rng.uniform(-2.0, 0.0, 6), rng.uniform(0.0, 1.0, 6)
    return affine_response(base, reference, own, cross, usual_price=rng.uniform(0.5, 1.5, 6))


def one_zone(context: DayContext, zone: int) -> DayContext:
    keep = np.array([zone])
    forecast = type(context.forecast)(
        *(getattr(context.forecast, field.name)[:, keep] for field in fields(context.forecast))
    )
    return replace(
        context,
        forecast=forecast,
        errors=context.errors[:, :, keep],
        reference=context.reference[:, keep],
        limit=context.limit[:, keep],
        charger_limit=context.charger_limit[keep],
        rules=context.rules.subset(keep),
        yesterday=context.yesterday.subset(keep),
    )


# --- Demand model ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(5))
def test_demand_model_is_concave_and_consistent(seed: int) -> None:
    rng = np.random.default_rng(seed)
    model = random_response(rng)
    assert check_curvature(model) >= -1e-9
    assert (model.shift_total() <= -MAX_SHIFT_SHARE * model.own + 1e-9).all()
    price = model.reference * rng.uniform(0.7, 1.4, size=model.shape)
    change = price - model.reference
    by_operator = model.base.ravel() + model.operator() @ change.ravel()
    by_matrix = model.base + np.einsum("zij,jz->iz", model.matrix(), change)
    np.testing.assert_allclose(model.demand(price).ravel(), by_operator, atol=1e-8)
    np.testing.assert_allclose(model.demand(price), by_matrix, atol=1e-8)
    np.testing.assert_allclose(model.demand(model.reference), model.base)


def test_non_concave_demand_model_is_rejected() -> None:
    """More shifting than own response would let the optimizer create demand from nothing."""
    ones = np.ones((24, 1))
    link = np.vstack([np.full((23, 1), 1.0), np.zeros((1, 1))])
    with pytest.raises(CurvatureError, match="negative"):
        check_curvature(Response(ones, ones, -ones, (Link(link, link),)))
    with pytest.raises(CurvatureError, match="not finite"):
        check_curvature(Response(ones, ones, np.full_like(ones, np.nan), (Link(link, link),)))


def test_wrong_signs_are_rejected() -> None:
    ones = np.ones((24, 1))
    with pytest.raises(ValueError, match="cannot be positive"):
        affine_response(ones, ones, 0.1, 0.0)
    with pytest.raises(ValueError, match="cannot be negative"):
        affine_response(ones, ones, -0.1, -0.1)


def test_logarithmic_mean() -> None:
    first, second = np.array([1.0, 0.3, 2.0]), np.array([1.0, 0.9, 1.0])
    mean = logarithmic_mean(first, second)
    np.testing.assert_allclose((first - second)[1:] / mean[1:], np.log(first / second)[1:])
    assert mean[0] == 1.0


# --- Rules ----------------------------------------------------------------------------------


def test_contradictory_rules_are_rejected(window: Window) -> None:
    rules, yesterday = window.rules, window.start
    rules.assert_feasible(yesterday)
    with pytest.raises(InfeasibleRulesError, match="p_min <= p_cap <= p_max"):
        replace(rules, cap=rules.low - 0.01).assert_feasible(yesterday)
    with pytest.raises(InfeasibleRulesError, match="p_min <= p_cap <= p_max"):
        replace(rules, cap=rules.high + 0.01).assert_feasible(yesterday)
    far_away = Yesterday(rules.high + rules.ramp + 0.5, yesterday.mean_price)
    with pytest.raises(InfeasibleRulesError, match="cannot be reached"):
        rules.assert_feasible(far_away)
    slow = replace(rules, ramp=np.full_like(rules.ramp, 1e-4))
    with pytest.raises(InfeasibleRulesError, match="fall fast enough"):
        slow.assert_feasible(Yesterday(rules.high, yesterday.mean_price))


@pytest.mark.parametrize("seed", range(8))
def test_any_wish_can_be_fitted_to_the_rules(window: Window, seed: int) -> None:
    rng = np.random.default_rng(seed)
    rules = window.rules
    yesterday = Yesterday(
        rng.uniform(rules.low, rules.high), rules.cap * rng.uniform(0.9, 1.05, rules.cap.size)
    )
    wish = rng.uniform(-1.0, 4.0, size=(24, rules.cap.size))
    assert rules.violations(fit_to_rules(wish, rules, yesterday), yesterday) == []


def test_every_broken_rule_is_reported(window: Window) -> None:
    context = window.contexts[0]
    rules, price = context.rules, flat_tariff(context).price
    assert rules.violations(price, context.yesterday) == []
    for name, broken in {
        "bounds": price + rules.high,
        "ramp": price + np.where(np.arange(24)[:, None] == 12, -2 * rules.ramp, 0.0),
        "average cap": price * 1.05,
        "day-over-day": price * 0.4,
        "finite": np.where(np.arange(24)[:, None] == 3, np.nan, price),
    }.items():
        assert name in "; ".join(rules.violations(broken, context.yesterday)), name


# --- Optimizer ------------------------------------------------------------------------------


@pytest.mark.parametrize("version", ["point", "stochastic", "coupled"])
def test_no_valid_tariff_beats_the_solver(
    window: Window, city: CityPanel, make: MakeProblem, settings: Settings, version: str
) -> None:
    """Optimality is checked with the NumPy objective, not with what the solver reports."""
    context = window.contexts[0]
    feeders = feeder_limits(city.before(context.day), 3, share_of_peak=0.7)
    chosen = replace(settings, feeders=feeders if version == "coupled" else None)
    problem = make(context, version != "point", chosen)
    program, _ = build(problem)
    assert program.is_dcp()
    assert program.is_qp()
    price = solved(problem)
    best = objective(problem, price)
    if version == "coupled":
        uncoupled = replace(problem, feeders=None)
        assert objective(problem, solved(uncoupled)) < best - 1.0, "the feeder limits bind"
    assert context.rules.violations(price, context.yesterday) == []
    rng = np.random.default_rng(0)
    others = [flat_tariff(context).price, time_of_use_tariff(context).price]
    wishes = (price + rng.normal(0, size, size=price.shape) for size in (0.01, 0.05, 0.2) * 10)
    others += [fit_to_rules(wish, context.rules, context.yesterday) for wish in wishes]
    tolerance = 1e-6 * abs(best)
    assert all(objective(problem, other) <= best + tolerance for other in others)


def test_pruned_program_gives_the_same_tariff(window: Window, make: MakeProblem) -> None:
    problem = make(window.contexts[0])
    pruned, full = solved(problem), solved(problem, prune=False)
    np.testing.assert_allclose(pruned, full, atol=2e-3)
    assert objective(problem, pruned) == pytest.approx(objective(problem, full), rel=1e-6)


def test_runs_are_deterministic(
    window: Window, city_config: Config, response: DemandResponse, settings: Settings
) -> None:
    def once() -> FloatArray:
        context = window.contexts[1]
        return optimized_tariff(context, settings, city_config.pricing, response, True, 7).price

    np.testing.assert_array_equal(once(), once())


def test_tariff_of_a_zone_does_not_depend_on_other_zones(window: Window, make: MakeProblem) -> None:
    """Finding B7: prices used to be scaled over the whole batch, and one row gave NaN."""
    context = window.contexts[0]
    together = solved(make(context, stochastic=False))
    for zone in (0, 7):
        alone = solved(make(one_zone(context, zone), stochastic=False))
        assert np.isfinite(alone).all()
        np.testing.assert_allclose(alone[:, 0], together[:, zone], atol=1e-3)
    assert np.isfinite(solved(make(one_zone(context, 3)))).all()


def test_forecast_drives_the_tariff(window: Window, make: MakeProblem) -> None:
    """Finding B8: forecasts never reached the old prices."""
    context = window.contexts[0]
    before = solved(make(context, stochastic=False))
    busy = context.forecast.point.copy()
    busy[18:21] *= 2.5
    after = solved(make(replace(context, forecast=replace(context.forecast, point=busy)), False))
    assert (after[18:21].mean(axis=0) > before[18:21].mean(axis=0) + 0.01).all()


def test_prices_are_not_pinned_to_the_ceiling(window: Window, make: MakeProblem) -> None:
    """A constant elasticity without rules or costs pushes every price to its maximum."""
    price = solved(make(window.contexts[0]))
    assert (price > window.rules.high - 1e-3).mean() < 0.5
    assert (np.ptp(price, axis=0) > 0.01).all()


def test_only_the_past_matters(
    city: CityPanel, city_config: Config, response: DemandResponse, settings: Settings
) -> None:
    """Changing everything from the priced day onwards must not change its tariff."""
    day = city_config.forecast.holdout[0]
    first = city.rows(day, day).start
    energy, posted, pile_hours = city.energy.copy(), city.posted.copy(), city.pile_hours.copy()
    energy[first:] *= 3.0
    posted[first:] *= 0.5
    pile_hours[first:] *= 0.1
    changed = replace(city, energy=energy, posted=posted, pile_hours=pile_hours)
    archive = naive_archive(city, city_config.forecast)
    prices = []
    for panel in (city, changed):
        context = build_window(panel, archive, (day, day), city_config.pricing).contexts[0]
        decision = optimized_tariff(context, settings, city_config.pricing, response, True, 7)
        prices.append(decision.price)
    np.testing.assert_array_equal(*prices)


def test_each_day_starts_from_the_previous_tariff(
    window: Window, city_config: Config, response: DemandResponse, settings: Settings
) -> None:
    decisions = roll(
        window,
        lambda context: optimized_tariff(
            context, settings, city_config.pricing, response, False, 7
        ),
    )
    assert not any(decision.fallback_triggered for decision in decisions)
    assert window.rules.violations(tariff(decisions), window.start) == []


# --- Risk, feeders and fairness -------------------------------------------------------------


@pytest.mark.parametrize("level", [0.0, 0.5, 0.9, 0.93])
def test_cvar_matches_its_definition(level: float) -> None:
    losses = np.random.default_rng(2).gamma(2.0, 10.0, size=(30, 4))
    # Rockafellar and Uryasev: the minimum over t is reached at one of the losses.
    beyond = np.maximum(losses[:, None] - losses[None], 0).mean(axis=0) / (1 - level)
    np.testing.assert_allclose(cvar(losses, level), (losses + beyond).min(axis=0))


def test_tail_weight_lowers_tail_overload(
    window: Window, make: MakeProblem, settings: Settings
) -> None:
    context = replace(window.contexts[0], limit=0.9 * window.contexts[0].limit)

    def tail_overload(risk: float) -> float:
        problem = make(context, True, replace(settings, risk_weight=risk))
        price = solved(problem)
        demand = np.array([item.demand(price) for item in problem.scenarios])
        return float(cvar(np.maximum(demand - context.limit, 0).sum(axis=1), 0.9).sum())

    assert tail_overload(5.0) < tail_overload(0.0)


def test_unlimited_feeders_change_nothing_and_tight_ones_bind(
    window: Window, city: CityPanel, make: MakeProblem, settings: Settings
) -> None:
    context = window.contexts[0]
    history = city.before(context.day)
    separate = solved(make(context, False))
    loose = Feeders(neighbourhoods(history, 3), np.full(3, 1e9))
    coupled = solved(make(context, False, replace(settings, feeders=loose)))
    np.testing.assert_allclose(coupled, separate, atol=2e-3)
    tight = feeder_limits(history, 3, share_of_peak=0.7)
    problem = make(context, False, replace(settings, feeders=tight))

    def feeder_overload(price: FloatArray) -> float:
        load = problem.scenarios[0].demand(price) @ tight.members.T.astype(float)
        return float(np.maximum(load - tight.limit, 0).sum())

    assert feeder_overload(solved(problem)) < feeder_overload(separate) - 1.0


def test_every_zone_belongs_to_one_neighbourhood(city: CityPanel) -> None:
    members = neighbourhoods(city, 5)
    assert members.shape == (5, city.n_zones)
    assert (members.sum(axis=0) == 1).all()
    assert members.sum(axis=1).min() >= 1


def test_bill_neutral_tariff_keeps_the_average_bill(
    window: Window, make: MakeProblem, settings: Settings
) -> None:
    context = window.contexts[0]
    free = make(context, False)
    neutral = make(context, False, replace(settings, fairness="average and bill"))
    assert neutral.bill_excess(solved(neutral)).max() <= 1e-5
    assert neutral.bill_excess(solved(free)).max() > 0.01
    assert objective(neutral, solved(neutral)) > objective(neutral, solved(free))


def test_unavoidable_bill_rise_does_not_block_the_other_zones(
    window: Window, make: MakeProblem, settings: Settings
) -> None:
    """After a price cut below the allowed range, the bill of that zone has to rise."""
    reference = window.contexts[0].reference.copy()
    reference[:, 4] = 0.5 * window.rules.low[4]
    context = replace(window.contexts[0], reference=reference)
    problem = make(context, False, replace(settings, fairness="average and bill"))
    price = solved(problem)
    assert context.rules.violations(price, context.yesterday) == []
    excess = problem.bill_excess(price)[0]
    assert excess[4] > 0.1
    assert np.delete(excess, 4).max() <= 1e-5


# --- Scenarios and configuration ------------------------------------------------------------


def test_scenarios_replay_whole_days_of_errors(window: Window) -> None:
    context = window.contexts[0]
    forecast, errors = context.forecast, context.errors
    unlimited = np.full(errors.shape[2], np.inf)
    drawn = demand_scenarios(forecast, errors, unlimited, 25, np.random.default_rng(0))
    again = demand_scenarios(forecast, errors, unlimited, 25, np.random.default_rng(0))
    np.testing.assert_array_equal(drawn, again)
    assert drawn.shape == (25, *forecast.point.shape)
    assert (drawn >= 0).all()
    path = (drawn[4, :, 2] - forecast.point[:, 2]) / forecast.spread[:, 2]
    distance = np.abs(errors - path[None, :, None]).max(axis=1)
    assert distance.min() < 1e-9, "each error path comes from one zone on one past day"
    capped = demand_scenarios(
        forecast, errors, 0.5 * forecast.point.max(axis=0), 25, np.random.default_rng(0)
    )
    assert (capped <= 0.5 * forecast.point.max(axis=0) + 1e-9).all()


def test_cost_scenarios_have_the_same_average(city_config: Config) -> None:
    costs = city_config.pricing.costs
    averages = {name: np.mean(costs.hourly(name)) for name in costs.energy_per_kwh}
    assert max(averages.values()) - min(averages.values()) < 0.005
    with pytest.raises(ValueError, match="both valley and peak"):
        CostsConfig.model_validate(costs.model_dump() | {"peak_hours": [0, 18]})


def test_required_solvers_are_installed() -> None:
    assert {"CLARABEL", "OSQP"} <= set(cp.installed_solvers())


def test_rules_come_from_past_prices(window: Window, city: CityPanel) -> None:
    rules: Rules = window.rules
    history = city.before(window.contexts[0].day)
    np.testing.assert_allclose(rules.cap, history.posted[-7 * 24 :].mean(axis=0))
    assert (rules.low <= np.quantile(history.posted, 0.01, axis=0) + 1e-12).all()
    assert (rules.high >= np.quantile(history.posted, 0.99, axis=0) - 1e-12).all()
