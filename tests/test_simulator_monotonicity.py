import json
from dataclasses import replace
from datetime import timedelta

import numpy as np
import pytest

from ev_tariff.artifacts import write_json
from ev_tariff.config import Config
from ev_tariff.data.panel import CityPanel, FloatArray
from ev_tariff.elasticity.estimate import DemandResponse
from ev_tariff.optimization.policies import flat_tariff, time_of_use_tariff
from ev_tariff.optimization.response import affine_response
from ev_tariff.optimization.rules import InfeasibleRulesError, fit_to_rules
from ev_tariff.simulation.benchmark import (
    AT_CAP,
    CONTROLS,
    FLAT,
    HISTORICAL,
    ORACLE,
    POINT,
    STOCHASTIC,
    Benchmark,
    run_benchmark,
)
from ev_tariff.simulation.evaluator import Costs, World, operating_value, outcome
from ev_tariff.simulation.judge import Judge, hourly_costs
from ev_tariff.simulation.oracle import OracleError, OracleResult, perfect_foresight
from ev_tariff.simulation.window import Window, roll, tariff
from tests.synthetic import naive_archive

HOURS, ZONES = 48, 6


def random_world(seed: int, own: tuple[float, float] = (-1.5, -0.1)) -> World:
    rng = np.random.default_rng(seed)
    return World(
        actual=rng.gamma(2.0, 60.0, size=(HOURS, ZONES)),
        posted=rng.uniform(0.4, 1.6, size=(HOURS, ZONES)),
        own=rng.uniform(*own, ZONES),
        cross=rng.uniform(0.0, 0.4, ZONES),
    )


# --- Response of the simulated drivers ------------------------------------------------------


@pytest.mark.parametrize("seed", range(4))
def test_historical_prices_give_historical_demand(seed: int) -> None:
    world = random_world(seed)
    np.testing.assert_array_equal(world.demand(world.posted), world.actual)


@pytest.mark.parametrize("seed", range(4))
def test_raising_one_price_lowers_that_hour_and_never_its_neighbours(seed: int) -> None:
    world = random_world(seed)
    rng = np.random.default_rng(seed)
    price = world.posted * rng.uniform(0.8, 1.25, size=world.posted.shape)
    before = world.demand(price)
    for hour in (0, 1, 13, HOURS - 1):
        raised = price.copy()
        raised[hour] *= 1.1
        change = world.demand(raised) - before
        assert (change[hour] < 0).all()
        nearby = [other for other in range(hour - 2, hour + 3) if other != hour]
        nearby = [other for other in nearby if 0 <= other < HOURS]
        far = [other for other in range(HOURS) if abs(other - hour) > 2]
        np.testing.assert_allclose(change[far], 0.0, atol=1e-9)
        assert (change.sum(axis=0) < 0).all(), "a higher price never creates demand"
        at_history = world.posted.copy()
        at_history[hour] *= 1.1
        moved = world.demand(at_history) - world.actual
        assert (moved[nearby] >= 0).all(), "drivers move to nearby hours"


@pytest.mark.parametrize("own", [-1.5, -1.0, -0.4, -0.2])
def test_higher_prices_all_day_lower_total_demand(own: float) -> None:
    base = random_world(1)
    world = World.uniform(base.actual, base.posted, own, 0.125)
    totals = [world.demand(base.posted * factor).sum() for factor in (0.7, 0.9, 1.0, 1.2, 1.6)]
    assert totals == sorted(totals, reverse=True)


def test_drivers_with_zero_elasticity_do_not_react() -> None:
    base = random_world(2)
    world = World.uniform(base.actual, base.posted, own=0.0, cross=0.25)
    price = base.posted * np.random.default_rng(0).uniform(0.5, 2.0, size=base.posted.shape)
    np.testing.assert_allclose(world.demand(price), base.actual)


def test_shifting_moves_energy_but_never_creates_it() -> None:
    world = random_world(3)
    price = world.posted * np.random.default_rng(1).uniform(0.6, 1.7, size=world.posted.shape)
    lost_only = replace(world, own=world.own + 3 * np.minimum(world.cross, -0.3 * world.own))
    without_shift = replace(lost_only, cross=np.zeros(ZONES))
    np.testing.assert_allclose(
        world.demand(price).sum(axis=0), without_shift.demand(price).sum(axis=0)
    )
    assert np.abs(world.demand(price) - without_shift.demand(price)).max() > 1.0


@pytest.mark.parametrize("seed", range(3))
def test_demand_stays_positive_at_extreme_prices(seed: int) -> None:
    world = random_world(seed)
    rng = np.random.default_rng(seed)
    price = np.exp(rng.uniform(np.log(0.01), np.log(100.0), size=world.posted.shape))
    assert (world.demand(price) > 0).all()


def test_invalid_tariffs_raise() -> None:
    world = random_world(0)
    with pytest.raises(ValueError, match="positive"):
        world.demand(np.zeros_like(world.posted))
    with pytest.raises(ValueError, match="cover every hour"):
        world.demand(world.posted[:24])


def test_random_worlds_are_seeded_and_unbiased() -> None:
    base = random_world(0)
    arguments = (base.actual, base.posted, (-0.8, -0.2), (0.0, 0.25), 0.05)
    first = World.random(*arguments, np.random.default_rng(5))
    second = World.random(*arguments, np.random.default_rng(5))
    np.testing.assert_array_equal(first.actual, second.actual)
    np.testing.assert_array_equal(first.own, second.own)
    assert (first.own >= -0.8).all()
    assert (first.own <= -0.2).all()
    noise = first.actual / base.actual
    assert noise.mean() == pytest.approx(1.0, abs=0.02)


def test_simulator_differs_from_the_optimizers_model() -> None:
    """Otherwise the optimizer would be graded with its own assumptions."""
    base = random_world(4)
    world = World.uniform(base.actual, base.posted, -0.5, 0.125)
    line = affine_response(base.actual, base.posted, -0.5, 0.125)
    doubled = 2 * base.posted
    simulated, straight = world.demand(doubled).sum(), line.demand(doubled).sum()
    assert simulated > 1.03 * straight


def test_slopes_match_finite_differences() -> None:
    world = random_world(5)
    price = world.posted * np.random.default_rng(2).uniform(0.8, 1.3, size=world.posted.shape)
    slopes = world.linearize(price).matrix()
    for hour in (0, 1, 20, HOURS - 1):
        step = np.zeros_like(price)
        step[hour] = 1e-6
        numeric = (world.demand(price + step) - world.demand(price - step)) / 2e-6
        np.testing.assert_allclose(numeric, slopes[:, :, hour].T, atol=1e-4)


# --- Scoring --------------------------------------------------------------------------------


def test_outcome_on_a_day_worked_out_by_hand() -> None:
    price = np.full((24, 1), 1.0)
    price[12:] = 0.5
    demand = np.full((24, 1), 10.0)
    demand[3] = 40.0
    costs = Costs(np.full(24, 0.25), peak_charge=2.0, overload=3.0)
    result = outcome(price, demand, np.full((24, 1), 30.0), costs, np.array([0.9]))
    revenue = 11 * 10 * 1.0 + 40 * 1.0 + 12 * 10 * 0.5
    margin = revenue - 0.25 * 270
    assert result["revenue_cny"] == pytest.approx(revenue)
    assert result["margin_cny"] == pytest.approx(margin)
    assert result["operating_value_cny"] == pytest.approx(margin - 2.0 * 40 - 3.0 * 10)
    assert result["average_price_paid"] == pytest.approx(revenue / 270)
    assert result["overload_kwh"] == pytest.approx(10.0)
    assert result["overload_hours_share"] == pytest.approx(1 / 24)
    assert result["peak_to_average"] == pytest.approx(40 / (270 / 24))
    assert result["load_factor"] == pytest.approx((270 / 24) / 40)
    assert result["mean_hourly_step"] == pytest.approx((0.1 + 0.5) / 24)
    assert result["max_hourly_step"] == pytest.approx(0.5)


# --- Oracle ---------------------------------------------------------------------------------


def run_oracle(window: Window, config: Config, start: FloatArray) -> OracleResult:
    return perfect_foresight(
        World.uniform(window.actual, window.posted, -0.5, 0.125),
        window.limit,
        hourly_costs(config.pricing),
        window.rules,
        window.start,
        start,
        solver="CLARABEL",
        time_limit=60,
    )


def test_oracle_beats_every_valid_tariff(window: Window, city_config: Config) -> None:
    flat = tariff(roll(window, flat_tariff))
    usual = tariff(roll(window, time_of_use_tariff))
    oracle = run_oracle(window, city_config, flat)
    other_start = run_oracle(window, city_config, usual)
    assert window.rules.violations(oracle.price, window.start) == []
    assert oracle.unfinished_zones == 0
    np.testing.assert_allclose(oracle.value, other_start.value, rtol=1e-3)

    world = World.uniform(window.actual, window.posted, -0.5, 0.125)
    costs = hourly_costs(city_config.pricing)

    def value(price: FloatArray) -> FloatArray:
        return operating_value(price, world.demand(price), window.limit, costs).sum(axis=0)

    np.testing.assert_allclose(value(oracle.price), oracle.value)
    rng = np.random.default_rng(3)
    for scale in (0.01, 0.05, 0.2):
        wish = oracle.price + rng.normal(0, scale, size=oracle.price.shape)
        yesterday, days = window.start, []
        for day in range(len(window.contexts)):
            days.append(fit_to_rules(wish[24 * day : 24 * day + 24], window.rules, yesterday))
            yesterday = type(yesterday).of(days[-1])
        assert (value(np.concatenate(days)) <= oracle.value * (1 + 1e-4)).all()


def test_oracle_needs_a_valid_start(window: Window, city_config: Config) -> None:
    too_high = np.tile(window.rules.high + 1, (len(window.actual), 1))
    with pytest.raises(OracleError, match="breaks a rule"):
        run_oracle(window, city_config, too_high)


def test_oracle_checks_that_the_rules_are_feasible(window: Window, city_config: Config) -> None:
    rules = replace(window.rules, cap=window.rules.low - 0.01)
    contradictory = replace(
        window, contexts=tuple(replace(context, rules=rules) for context in window.contexts)
    )
    start = tariff(roll(window, flat_tariff))
    with pytest.raises(InfeasibleRulesError, match="p_min <= p_cap <= p_max"):
        run_oracle(contradictory, city_config, start)


# --- The whole benchmark on the synthetic city ----------------------------------------------


@pytest.fixture(scope="module")
def small(city_config: Config) -> Config:
    """Three priced days and small sweeps, so that the benchmark takes seconds."""
    first = city_config.forecast.holdout[0]
    simulation = city_config.pricing.simulation.model_copy(
        update={
            "tuning_worlds": 5,
            "worlds": 10,
            "stress_own_elasticity": (-1.0, 0.0),
            "risk_grid": (0.0, 0.25),
            "smoothness_grid": (0.3,),
            "peak_multipliers": (1.0, 3.0),
            "grid_shares": (1.0,),
        }
    )
    optimizer = city_config.pricing.optimizer.model_copy(update={"scenario_count": 20})
    pricing = city_config.pricing.model_copy(
        update={"simulation": simulation, "optimizer": optimizer}
    )
    forecast = city_config.forecast.model_copy(
        update={"holdout": (first, first + timedelta(days=2))}
    )
    return city_config.model_copy(update={"pricing": pricing, "forecast": forecast})


@pytest.fixture(scope="module")
def benchmark(city: CityPanel, small: Config, response: DemandResponse) -> Benchmark:
    return run_benchmark(city, naive_archive(city, small.forecast), response, small)


def test_benchmark_covers_seven_policies_and_keeps_the_rules(benchmark: Benchmark) -> None:
    policies = benchmark.report["policies"]
    assert len(policies) == 7
    for name, row in policies.items():
        assert row["regret_cny"] >= 0 or name == AT_CAP, name
        assert (row["rule_violations"] == []) or name in CONTROLS, name
    assert policies[ORACLE]["regret_cny"] == 0
    assert policies[HISTORICAL]["operating_value_vs_historical_actual_pct"] == 0
    for name in (POINT, STOCHASTIC):
        assert policies[name]["solver"] == {
            "statuses": {"OPTIMAL": 3},
            "fallbacks": 0,
            "reasons": [],
        }
    gate = benchmark.report["gate"]
    assert gate["follows_convex_programming_rules"]
    assert gate["rules_hold_for_every_policy"]
    assert gate["curvature_is_concave"]
    assert gate["oracle_is_an_upper_bound"]


def test_hourly_profile_adds_up_to_the_policy_totals(benchmark: Benchmark) -> None:
    days = len(benchmark.report["days"])
    for name, row in benchmark.report["policies"].items():
        hourly = benchmark.report["hourly"][name]
        energy = hourly["load_kw"] * days
        assert energy.sum() == pytest.approx(row["energy_kwh"])
        assert (energy * hourly["price_paid"]).sum() == pytest.approx(row["revenue_cny"])
        assert hourly["average_price"].mean() == pytest.approx(row["average_price"])


def test_limits_in_use_are_shares(benchmark: Benchmark) -> None:
    for name, row in benchmark.report["policies"].items():
        assert (row["limits_in_use"] is None) == (name in CONTROLS)
        if row["limits_in_use"]:
            assert all(0 <= share <= 1 for share in row["limits_in_use"].values())
    flat = benchmark.report["policies"][FLAT]["limits_in_use"]
    assert flat["days_at_the_average_cap"] > 0.5, "the flat tariff is set at the cap"


def test_benchmark_report_is_strict_json(
    benchmark: Benchmark, tmp_path_factory: pytest.TempPathFactory
) -> None:
    path = tmp_path_factory.mktemp("report") / "report.json"
    write_json(path, benchmark.report)
    assert json.loads(path.read_text(encoding="utf-8"))["gate"].keys() >= {"passed"}
    assert np.isfinite(benchmark.pareto.select_dtypes("number").to_numpy()).all()
    assert benchmark.pareto["deployed"].sum() == 1
    assert len(benchmark.tariffs) == 7 * 3 * 24 * 12


def test_without_price_response_every_policy_sells_the_same_energy(benchmark: Benchmark) -> None:
    rows = benchmark.report["stress_own_elasticity"]["0.0"]
    energy = [row["energy_kwh"] for row in rows.values()]
    assert max(energy) - min(energy) < 1e-6 * max(energy)


def test_judge_uses_the_same_worlds_for_every_policy(
    window: Window, city_config: Config, response: DemandResponse
) -> None:
    judge = Judge(window, hourly_costs(city_config.pricing), response)
    first, second = (judge.random_worlds(3, 0.05, seed=9) for _ in range(2))
    for one, other in zip(first, second, strict=True):
        np.testing.assert_array_equal(one.demand(window.posted), other.demand(window.posted))
