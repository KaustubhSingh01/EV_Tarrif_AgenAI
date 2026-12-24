import logging
from dataclasses import replace

import numpy as np
import pytest

from ev_tariff.config import AlertLimits, load_config
from ev_tariff.data.panel import CityPanel, FloatArray
from ev_tariff.features.build import day_table
from ev_tariff.forecasting.models import Forecast
from ev_tariff.monitoring.drift import (
    Check,
    RecentForecasts,
    forecast_checks,
    input_check,
    input_drift,
    input_reference,
    job_checks,
    load_check,
    population_stability,
    summarize,
)


@pytest.fixture(scope="module")
def limits() -> AlertLimits:
    return load_config().operations.alerts


@pytest.mark.parametrize(
    ("value", "low", "high", "status"),
    [
        (1.0, None, 1.0, "ok"),
        (1.1, None, 1.0, "alert"),
        (0.6, 0.7, 0.9, "alert"),
        (0.8, 0.7, 0.9, "ok"),
        (None, 0.7, 0.9, "not measured"),
    ],
)
def test_check_status(
    value: float | None, low: float | None, high: float | None, status: str
) -> None:
    assert Check("x", value, low, high).status == status


# --- Input drift ----------------------------------------------------------------------------


def test_population_stability_by_hand() -> None:
    before, now = np.array([0.5, 0.5]), np.array([0.8, 0.2])
    by_hand = 0.3 * np.log(0.8 / 0.5) + (-0.3) * np.log(0.2 / 0.5)
    assert population_stability(before, now) == pytest.approx(by_hand)
    assert population_stability(before, before) == 0
    assert np.isfinite(population_stability(before, np.array([1.0, 0.0])))


def test_training_inputs_do_not_drift_from_themselves(city: CityPanel) -> None:
    table = day_table(city, list(city.days[8:20]))
    drift = input_drift(input_reference(table), table)
    assert drift and max(drift.values()) == pytest.approx(0, abs=1e-12)


def test_changed_demand_is_detected(city: CityPanel, limits: AlertLimits) -> None:
    """Demand inputs are relative to the zone's level, so growth shows in the level inputs only."""
    reference = input_reference(day_table(city, list(city.days[8:20])))
    by_day = city.energy.reshape(-1, 24, city.n_zones)
    without_pattern = np.repeat(by_day.mean(axis=1), 24, axis=0)

    def drift(energy: FloatArray) -> dict[str, float]:
        table = day_table(replace(city, energy=energy), [city.days[21]])
        return input_drift(reference, table)

    usual, grown, flat = (drift(e) for e in (city.energy, 5 * city.energy, without_pattern))
    assert grown["log_week_level"] > usual["log_week_level"] + limits.input_psi
    assert grown["lag_24"] == pytest.approx(usual["lag_24"])
    assert flat["lag_24"] > usual["lag_24"] + limits.input_psi
    for changed in (grown, flat):
        assert list(changed.values()) == sorted(changed.values(), reverse=True)
        assert input_check(changed, limits).status == "alert"


def test_inputs_without_a_spread_across_zones_are_left_out(city: CityPanel) -> None:
    reference = input_reference(day_table(city, list(city.days[8:20])))
    assert not {"hour", "is_weekend", "dow_sin"} & set(reference)
    assert {"lag_24", "lag_168"} <= set(reference)


# --- Forecasts, jobs and load ---------------------------------------------------------------


def recent(error: float, width: float) -> RecentForecasts:
    actual = np.linspace(50, 150, 48)
    point = actual * (1 + error)
    forecast = Forecast(
        point=point,
        raw_low=point,
        raw_high=point,
        level=actual,
        low=point - width,
        high=point + width,
    )
    return RecentForecasts(2, actual, forecast, baseline=actual * 1.2)


def test_forecast_checks_compare_with_baseline_and_backtest(limits: AlertLimits) -> None:
    good = forecast_checks(recent(error=0.1, width=50), 0.1, limits)
    assert [check.value for check in good] == pytest.approx([0.5, 1.0, 1.0])
    assert [check.status for check in good] == ["ok", "ok", "alert"], "covers far too much"
    bad = forecast_checks(recent(error=0.3, width=1), 0.1, limits)
    assert [check.value for check in bad] == pytest.approx([1.5, 3.0, 0.0])
    assert {check.status for check in bad} == {"alert"}
    assert bad[0].detail["days"] == 2


def test_nothing_to_measure_is_not_a_pass(limits: AlertLimits) -> None:
    checks = [
        *forecast_checks(None, None, limits),
        input_check(None, limits),
        *job_checks([], limits),
        load_check(None, np.ones((24, 2)), np.array([1, 2]), limits),
    ]
    assert {check.status for check in checks} == {"not measured"}
    assert summarize(checks, "day")["alerts"] == []


def test_job_checks(limits: AlertLimits) -> None:
    jobs = [{"fallback_triggered": index == 0, "solve_seconds": 2.0} for index in range(10)]
    rate, seconds = job_checks(jobs, limits)
    assert (rate.value, rate.status) == (0.1, "alert")
    assert (seconds.value, seconds.status) == (2.0, "ok")


def test_load_check_names_the_worst_zones(limits: AlertLimits) -> None:
    limit = np.full((24, 3), 10.0)
    expected = np.full((24, 3), 9.0)
    expected[:6, 1] = 12.0
    expected[:12, 2] = 11.0
    check = load_check(expected, limit, np.array([7, 8, 9]), limits)
    assert check.value == pytest.approx(18 / 72) and check.status == "alert"
    assert check.detail["energy_over_limit_kwh"] == pytest.approx(24.0)
    assert set(check.detail["worst_zones"]) == {"8", "9"}


def test_every_alert_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    checks = [Check("calm", 0.0, high=1.0), Check("loud", 2.0, high=1.0)]
    with caplog.at_level(logging.WARNING):
        report = summarize(checks, "2022-07-13 publish")
    assert [alert["check"] for alert in report["alerts"]] == ["loud"]
    assert [record.fields["check"] for record in caplog.records] == ["loud"]
