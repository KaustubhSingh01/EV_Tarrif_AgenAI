from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy.linalg import qr

from ev_tariff.artifacts import read_json
from ev_tariff.config import Config, ElasticityConfig, load_config
from ev_tariff.elasticity.estimate import (
    DESIGNS,
    LOOSE,
    STRICT,
    Coefficient,
    DemandResponse,
    IdentificationError,
    Sample,
    absorb,
    decide,
    elasticity_report,
    fit,
    fit_ppml,
)
from ev_tariff.pipeline import ELASTICITY_REPORT, run_elasticity

DAYS, ZONES = 21, 40


@pytest.fixture(scope="module")
def settings() -> ElasticityConfig:
    return load_config().elasticity.model_copy(update={"bootstrap_replicates": 40})


def make_sample(elasticity: float, *, habits: float = 0.0, new_schedules: bool = True) -> Sample:
    """A panel with a known price response.

    `habits` adds night-time demand to exactly the zones that offer night discounts, which looks
    like a price response but is not one.
    """
    rng = np.random.default_rng(11)
    hour = np.arange(24)
    night = (hour < 8).astype(float)
    depth = np.where(np.arange(ZONES) % 2 == 0, rng.uniform(0.1, 0.4, ZONES), 0.0)
    strength = np.ones((DAYS, ZONES))
    if new_schedules:
        starts = rng.integers(4, DAYS - 4, ZONES)
        later = np.arange(DAYS)[:, None] >= starts
        strength = np.where(later, rng.uniform(0.2, 1.8, ZONES), 1.0)
    price = 1.0 - (strength * depth)[:, None, :] * night[None, :, None]
    level = rng.normal(5, 1, ZONES) + 0.3 * np.sin(2 * np.pi * hour / 24)[:, None]
    day_shock = rng.normal(0, 0.05, (DAYS, 24, 1))
    noise = rng.normal(0, 0.05, (DAYS, 24, ZONES))
    habit = habits * (depth > 0) * night[:, None]
    log_demand = level + habit + day_shock + noise + elasticity * np.log(price)
    return Sample(
        demand=np.exp(log_demand),
        price=price,
        weekday=(np.arange(DAYS) + 6) % 7,
        is_cbd=np.zeros(ZONES, dtype=bool),
        is_dynamic=depth > 0,
    )


def run(sample: Sample, design: str, settings: ElasticityConfig) -> Coefficient:
    regressors = {"log_price": np.log(sample.price)}
    result = fit(sample, np.log(sample.demand), regressors, design, settings, seed=1)
    return result.coefficients["log_price"]


@pytest.mark.parametrize("design", [LOOSE, STRICT])
def test_known_elasticity_is_recovered(design: str, settings: ElasticityConfig) -> None:
    result = run(make_sample(-0.6), design, settings)
    assert result.estimate == pytest.approx(-0.6, abs=0.05)
    assert result.interval[0] < -0.6 < result.interval[1]


@pytest.mark.parametrize("design", DESIGNS)
def test_matches_a_dummy_variable_regression(design: str, settings: ElasticityConfig) -> None:
    sample = make_sample(-0.6)
    days, zones = 14, 8
    small = Sample(
        sample.demand[:days, ::6, :zones],
        sample.price[:days, ::6, :zones],
        sample.weekday[:days],
        sample.is_cbd[:zones],
        sample.is_dynamic[:zones],
    )
    y, x = np.log(small.demand), np.log(small.price)
    day, hour, zone = (axis.ravel() for axis in np.indices(y.shape))
    labels = {
        "zone": zone,
        "date": day,
        "date_hour": day * 100 + hour,
        "zone_hour": zone * 100 + hour,
        "hour_of_week": small.weekday[day] * 100 + hour,
        "zone_hour_of_week": zone * 10_000 + small.weekday[day] * 100 + hour,
    }
    dummies = [pd.get_dummies(labels[effect], dtype=float).to_numpy() for effect in DESIGNS[design]]
    dummies = np.column_stack(dummies)
    _, triangle, order = qr(dummies, mode="economic", pivoting=True)
    rank = int((np.abs(np.diag(triangle)) > 1e-9).sum())
    matrix = np.column_stack([x.ravel(), dummies[:, order[:rank]]])
    ols = sm.OLS(y.ravel(), matrix).fit(
        cov_type="cluster", cov_kwds={"groups": zone, "use_correction": False}
    )
    ours = fit(small, y, {"log_price": x}, design, settings, seed=1, bootstrap=False)
    coefficient = ours.coefficients["log_price"]
    assert coefficient.estimate == pytest.approx(ols.params[0], rel=1e-6)
    variance = ols.cov_params()[0, 0] * ours.clusters / (ours.clusters - 1)
    assert coefficient.std_error == pytest.approx(np.sqrt(variance), rel=1e-6)


def test_poisson_recovers_elasticity_with_zero_demand_hours(settings: ElasticityConfig) -> None:
    sample = make_sample(-0.6)
    counts = np.random.default_rng(3).poisson(sample.demand / 40).astype(float)
    assert (counts == 0).mean() > 0.02
    thinned = Sample(counts, sample.price, sample.weekday, sample.is_cbd, sample.is_dynamic)
    result = fit_ppml(thinned, np.log(sample.price), LOOSE, settings, seed=1)
    assert result.coefficients["log_price"].estimate == pytest.approx(-0.6, abs=0.1)


def test_habits_fool_the_loose_model_but_not_the_strict_one(settings: ElasticityConfig) -> None:
    sample = make_sample(0.0, habits=0.3)
    loose, strict = run(sample, LOOSE, settings), run(sample, STRICT, settings)
    assert loose.estimate < -0.5, "drivers' habits look like a strong price response"
    assert loose.interval[1] < -0.2, "and a statistically significant one"
    assert strict.interval[0] < 0 < strict.interval[1], "the strict comparison finds none"


def test_absorb_leaves_no_group_means() -> None:
    sample = make_sample(-0.6)
    weights = np.random.default_rng(0).uniform(0.5, 2, sample.demand.shape)
    left = absorb(np.log(sample.demand), weights, STRICT, sample.weekday)
    assert np.abs((weights * left).sum(axis=0)).max() < 1e-7
    assert np.abs((weights * left).sum(axis=2)).max() < 1e-7


def test_constant_prices_raise(settings: ElasticityConfig) -> None:
    sample = make_sample(-0.6)
    flat = Sample(
        sample.demand, np.ones_like(sample.price), sample.weekday, sample.is_cbd, sample.is_dynamic
    )
    with pytest.raises(IdentificationError):
        run(flat, LOOSE, settings)


def test_clock_only_prices_cannot_be_identified_by_the_strict_model(
    settings: ElasticityConfig,
) -> None:
    with pytest.raises(IdentificationError):
        run(make_sample(-0.6, new_schedules=False), STRICT, settings)


# --- Decision rule -------------------------------------------------------------------------------


def coefficient(estimate: float, low: float, high: float) -> Coefficient:
    return Coefficient(estimate, 0.1, (low, high), (low, high), 0.01)


GOOD = {"residual_sd": 0.1, "placebo_p_value": 0.5, "leave_one_out": (-0.7, -0.5)}


def test_a_solid_estimate_is_used(settings: ElasticityConfig) -> None:
    response, checks = decide(coefficient(-0.6, -0.8, -0.4), **GOOD, config=settings)
    assert response.source == "measured"
    assert response.own == (-0.8, -0.4)
    assert all(checks.values())


@pytest.mark.parametrize(
    ("estimate", "change"),
    [
        (coefficient(0.4, 0.2, 0.6), {}),
        (coefficient(-0.6, -1.5, 0.3), {}),
        (coefficient(-0.6, -0.8, -0.4), {"residual_sd": 0.01}),
        (coefficient(-0.6, -0.8, -0.4), {"placebo_p_value": 0.01}),
        (coefficient(-0.6, -0.8, -0.4), {"leave_one_out": (-0.7, 0.1)}),
    ],
    ids=["wrong sign", "inconclusive", "no variation", "placebo fails", "one zone drives it"],
)
def test_weak_or_wrong_estimates_fall_back_to_the_band(
    settings: ElasticityConfig, estimate: Coefficient, change: dict
) -> None:
    response, checks = decide(estimate, **(GOOD | change), config=settings)
    assert response.source == "assumed_band"
    assert response.own == settings.prior_own
    assert not all(checks.values())


def test_an_unidentified_model_falls_back_to_the_band(settings: ElasticityConfig) -> None:
    response, checks = decide(None, 0.0, None, None, settings)
    assert response.source == "assumed_band"
    assert checks == {"every_step_is_identified": False}


@pytest.mark.parametrize("own", [(0.1, 0.3), (-0.5, 0.0), (-0.2, -0.8)])
def test_a_non_negative_elasticity_cannot_be_represented(own: tuple[float, float]) -> None:
    with pytest.raises(ValueError, match="must be negative"):
        DemandResponse("measured", own, (0.0, 0.2))


# --- Report --------------------------------------------------------------------------------------


def test_report_is_complete_and_reproducible(city, city_config: Config) -> None:
    quick = city_config.elasticity.model_copy(update={"bootstrap_replicates": 20})
    config = city_config.model_copy(update={"elasticity": quick})
    first = run_elasticity(config)
    text = (config.paths.artifacts_dir / ELASTICITY_REPORT).read_bytes()
    run_elasticity(config)
    assert (config.paths.artifacts_dir / ELASTICITY_REPORT).read_bytes() == text
    names = " ".join(first["specifications"])
    assert all(spec in names for spec in ("E1", "E1-strict", "E2", "E3", "E4"))
    for spec in first["specifications"].values():
        for value in spec["coefficients"].values():
            assert value["ci_clustered"][0] < value["estimate"] < value["ci_clustered"][1]
            assert value["ci_bootstrap"][0] < value["ci_bootstrap"][1]
    assert first["caveats"]
    saved = read_json(config.paths.artifacts_dir / ELASTICITY_REPORT)["decision"]
    assert DemandResponse.from_dict(saved).own[1] < 0


def test_a_city_without_tariff_changes_still_gets_a_report(city, city_config: Config) -> None:
    quick = city_config.elasticity.model_copy(update={"bootstrap_replicates": 20})
    clock_only = np.tile(city.posted[:24], (30, 1))
    report = elasticity_report(replace(city, posted=clock_only), quick, seed=1)
    assert "not_identified" in report["specifications"]["E1-strict"]
    assert "coefficients" in report["specifications"]["E1 log-log, demand + 1"]
    assert report["decision"]["source"] == "assumed_band"


def test_the_holdout_does_not_influence_the_decision(city, city_config: Config) -> None:
    quick = city_config.elasticity.model_copy(update={"bootstrap_replicates": 20})
    changed = city.energy.copy()
    changed[24 * 24 :] *= 3.0
    base = elasticity_report(city, quick, seed=1)
    other = elasticity_report(replace(city, energy=changed), quick, seed=1)
    for key in ("fixed_effect_ladder", "specifications", "decision", "clock_periods"):
        assert base[key] == other[key]
    assert base["fixed_effect_ladder_all_days"] != other["fixed_effect_ladder_all_days"]
