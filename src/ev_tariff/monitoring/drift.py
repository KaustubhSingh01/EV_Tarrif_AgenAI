"""Checks that run after every daily job. Each compares one number with its allowed range.

A check that has nothing to measure says so. It never counts as passed.
"""

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from ev_tariff.config import AlertLimits
from ev_tariff.data.panel import FloatArray, IntArray
from ev_tariff.features.build import DayTable
from ev_tariff.forecasting.metrics import point_scores
from ev_tariff.forecasting.models import Forecast
from ev_tariff.logging_utils import get_logger, log_event

BINS = 10
MIN_SHARE = 1e-4  # keeps the logarithm finite when a bin is empty
WORST_SHOWN = 5

logger = get_logger("monitoring")


@dataclass(frozen=True)
class Check:
    name: str
    value: float | None  # None: nothing to measure yet
    low: float | None = None
    high: float | None = None
    detail: Mapping[str, Any] = field(default_factory=dict)

    @property
    def status(self) -> Literal["ok", "alert", "not measured"]:
        if self.value is None:
            return "not measured"
        too_low = self.low is not None and self.value < self.low
        too_high = self.high is not None and self.value > self.high
        return "alert" if too_low or too_high else "ok"

    def as_dict(self) -> dict[str, Any]:
        return {
            "check": self.name,
            "status": self.status,
            "value": self.value,
            "allowed": [self.low, self.high],
            "detail": dict(self.detail),
        }


# --- Input drift ----------------------------------------------------------------------------


def _shares(values: FloatArray, edges: FloatArray) -> FloatArray:
    bins = np.searchsorted(edges, values, side="right")
    return np.asarray(np.bincount(bins, minlength=edges.size + 1) / values.size)


def input_reference(table: DayTable) -> dict[str, dict[str, FloatArray]]:
    """How the model inputs were distributed in training, in at most ten bins each.

    Inputs that are the same in every zone, such as the weekday, are left out. A single day cannot
    show how they are distributed.
    """
    zones = int(table.zone.max()) + 1
    reference = {}
    for name in table.names:
        values = table.column(name)
        if np.ptp(values.reshape(-1, zones), axis=1).max() == 0:
            continue
        edges = np.unique(np.quantile(values, np.linspace(0, 1, BINS + 1)[1:-1]))
        reference[name] = {"edges": edges, "shares": _shares(values, edges)}
    return reference


def population_stability(expected: FloatArray, observed: FloatArray) -> float:
    """Population stability index. 0 means no change, and above 0.25 is usually called a shift."""
    before, now = np.maximum(expected, MIN_SHARE), np.maximum(observed, MIN_SHARE)
    return float(((now - before) * np.log(now / before)).sum())


def input_drift(reference: Mapping[str, Mapping[str, Any]], table: DayTable) -> dict[str, float]:
    """Stability index of every input, largest first."""
    drift = {}
    for name, bins in reference.items():
        observed = _shares(table.column(name), np.asarray(bins["edges"], dtype=np.float64))
        drift[name] = population_stability(np.asarray(bins["shares"]), observed)
    return dict(sorted(drift.items(), key=lambda item: -item[1]))


def input_check(drift: Mapping[str, float] | None, limits: AlertLimits) -> Check:
    if drift is None:
        return Check("largest_input_shift_psi", None, high=limits.input_psi)
    worst = dict(list(drift.items())[:WORST_SHOWN])
    return Check(
        "largest_input_shift_psi", next(iter(worst.values())), None, limits.input_psi, worst
    )


# --- Forecast quality -----------------------------------------------------------------------


@dataclass(frozen=True)
class RecentForecasts:
    """The deployed model on recent days, all after its training, with what really happened."""

    days: int
    actual: FloatArray
    forecast: Forecast
    baseline: FloatArray


def forecast_checks(
    recent: RecentForecasts | None, backtest_wape: float | None, limits: AlertLimits
) -> list[Check]:
    names = ("forecast_error_vs_baseline", "forecast_error_vs_backtest", "interval_coverage")
    ranges = (
        (None, limits.error_vs_baseline),
        (None, limits.error_vs_backtest),
        limits.coverage,
    )
    values: list[float | None] = [None, None, None]
    detail: dict[str, Any] = {"days": 0}
    if recent is not None and backtest_wape is not None:
        forecast = recent.forecast
        if forecast.low is None or forecast.high is None:
            raise ValueError("The deployed model has no calibrated intervals")
        wape = point_scores(recent.actual, forecast.point)["wape"]
        baseline = point_scores(recent.actual, recent.baseline)["wape"]
        inside = (recent.actual >= forecast.low) & (recent.actual <= forecast.high)
        values = [wape / baseline, wape / backtest_wape, float(inside.mean())]
        detail = {"days": recent.days, "wape": wape, "baseline_wape": baseline}
    return [
        Check(name, value, low, high, detail)
        for name, value, (low, high) in zip(names, values, ranges, strict=True)
    ]


# --- Jobs and load --------------------------------------------------------------------------


def job_checks(jobs: Sequence[Mapping[str, Any]], limits: AlertLimits) -> list[Check]:
    """Fallbacks and solve times over the most recent jobs."""
    detail = {"jobs": len(jobs)}
    fallback_rate = seconds = None
    if jobs:
        fallback_rate = float(np.mean([job["fallback_triggered"] for job in jobs]))
        seconds = float(np.quantile([job["solve_seconds"] for job in jobs], 0.95))
    return [
        Check("fallback_rate", fallback_rate, None, limits.fallback_rate, detail),
        Check("solve_seconds_p95", seconds, None, limits.solve_seconds_p95, detail),
    ]


def load_check(
    expected: FloatArray | None, limit: FloatArray, zone_ids: IntArray, limits: AlertLimits
) -> Check:
    """Share of zone-hours expected above the local limit at the new prices."""
    name = "expected_overload_share"
    if expected is None:
        return Check(name, None, high=limits.overload_share)
    over = np.maximum(expected - limit, 0)
    by_zone = over.sum(axis=0)
    worst = [index for index in np.argsort(-by_zone)[:WORST_SHOWN] if by_zone[index] > 0]
    detail = {
        "energy_over_limit_kwh": float(over.sum()),
        "worst_zones": {str(zone_ids[index]): float(by_zone[index]) for index in worst},
    }
    return Check(name, float((over > 0).mean()), None, limits.overload_share, detail)


def summarize(checks: Sequence[Check], label: str) -> dict[str, Any]:
    """All checks, plus the failed ones again as alerts. Every alert is also logged."""
    alerts = [check for check in checks if check.status == "alert"]
    for check in alerts:
        log_event(
            logger,
            "monitoring_alert",
            logging.WARNING,
            label=label,
            check=check.name,
            value=check.value,
            allowed=[check.low, check.high],
        )
    return {
        "checks": [check.as_dict() for check in checks],
        "alerts": [check.as_dict() for check in alerts],
    }
