"""How charging demand responds to price, and how far the data can tell.

Tariffs mostly follow the clock, and so do drivers. The module therefore reports how much price
variation is left after removing habits, and it lets only the strictest comparison (same zone and
hour, across days) decide whether a measured elasticity may reach the optimizer. The rule was fixed
in PLAN.md section 6 before the full regressions were run.

Arrays are shaped (days, 24 hours, zones).
"""

import logging
import os
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Literal, Self

import numpy as np
from scipy import stats

from ev_tariff.config import ElasticityConfig
from ev_tariff.data.panel import BoolArray, CityPanel, FloatArray, IntArray
from ev_tariff.logging_utils import get_logger, log_event

logger = get_logger("elasticity")

SCHEDULE_TOLERANCE = 0.005  # CNY/kWh. Smaller differences are rounding, not a new tariff.
MAX_SWEEPS = 500
WORKERS = min(8, os.cpu_count() or 1)
MIN_USABLE_DRAWS = 0.8

# Fixed effects, from loosest to strictest.
DESIGNS: dict[str, tuple[str, ...]] = {
    "zone": ("zone",),
    "zone + hour_of_week": ("zone", "hour_of_week"),
    "zone + date_hour": ("zone", "date_hour"),
    "zone_hour + date": ("zone_hour", "date"),
    "zone_hour + date_hour": ("zone_hour", "date_hour"),
    "zone_hour_of_week + date_hour": ("zone_hour_of_week", "date_hour"),
}
LOOSE = "zone + hour_of_week"
STRICT = "zone_hour + date_hour"


class IdentificationError(ValueError):
    """The price does not vary enough to estimate anything under this design."""


@dataclass(frozen=True)
class Sample:
    demand: FloatArray
    price: FloatArray
    weekday: IntArray
    is_cbd: BoolArray
    is_dynamic: BoolArray

    @classmethod
    def from_panel(cls, panel: CityPanel) -> Self:
        shape = (-1, 24, panel.n_zones)
        return cls(
            demand=panel.energy.reshape(shape),
            price=panel.posted.reshape(shape),
            weekday=panel.weekday[::24],
            is_cbd=panel.zones["is_cbd"].to_numpy(dtype=bool),
            is_dynamic=panel.zones["is_dynamic"].to_numpy(dtype=bool),
        )

    def keep_days(self, days: slice) -> Self:
        return type(self)(
            self.demand[days],
            self.price[days],
            self.weekday[days],
            self.is_cbd,
            self.is_dynamic,
        )

    @property
    def price_varies(self) -> BoolArray:
        return np.ptp(self.price, axis=(0, 1)) > SCHEDULE_TOLERANCE


@dataclass(frozen=True)
class Coefficient:
    estimate: float
    std_error: float
    ci_clustered: tuple[float, float]
    ci_bootstrap: tuple[float, float]
    p_value: float

    @property
    def interval(self) -> tuple[float, float]:
        """The wider of the two intervals. It is the one that is reported and used."""
        widths = [high - low for low, high in (self.ci_clustered, self.ci_bootstrap)]
        return self.ci_clustered if widths[0] >= widths[1] else self.ci_bootstrap

    def as_dict(self) -> dict[str, Any]:
        return {
            "estimate": self.estimate,
            "std_error": self.std_error,
            "ci_clustered": self.ci_clustered,
            "ci_bootstrap": self.ci_bootstrap,
            "ci": self.interval,
            "p_value": self.p_value,
        }


@dataclass(frozen=True)
class Fit:
    design: str
    coefficients: dict[str, Coefficient]
    observations: int
    clusters: int
    effective_clusters: float
    price_residual_sd: float
    unusable_draws: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "fixed_effects": self.design,
            "coefficients": {name: c.as_dict() for name, c in self.coefficients.items()},
            "observations": self.observations,
            "zones_with_price_changes": self.clusters,
            "effective_clusters": self.effective_clusters,
            "price_residual_sd": self.price_residual_sd,
            "unusable_bootstrap_draws": self.unusable_draws,
        }


@dataclass(frozen=True)
class NotIdentified:
    reason: str

    def as_dict(self) -> dict[str, Any]:
        return {"not_identified": self.reason}


# --- Fixed effects -------------------------------------------------------------------------------


def _group_mean(values: FloatArray, weights: FloatArray, axes: tuple[int, ...]) -> FloatArray:
    total = np.broadcast_to(weights, values.shape).sum(axis=axes, keepdims=True)
    summed = (weights * values).sum(axis=axes, keepdims=True)
    return np.divide(summed, total, out=np.zeros_like(summed), where=total > 0)


def _effect_mean(
    effect: str, values: FloatArray, weights: FloatArray, weekday: IntArray
) -> FloatArray:
    simple = {"zone": (0, 1), "date_hour": (2,), "date": (1, 2), "zone_hour": (0,)}
    if effect in simple:
        return _group_mean(values, weights, simple[effect])
    axes = {"hour_of_week": (0, 2), "zone_hour_of_week": (0,)}[effect]
    means = np.empty(values.shape if axes == (0,) else (*values.shape[:2], 1))
    for day in np.unique(weekday):
        rows = weekday == day
        rows_weight = weights[rows] if weights.shape[0] > 1 else weights
        means[rows] = _group_mean(values[rows], rows_weight, axes)
    return means


def absorb(values: FloatArray, weights: FloatArray, design: str, weekday: IntArray) -> FloatArray:
    """Residuals after removing the fixed effects, by alternating projections."""
    residual = values
    scale = float(np.abs(values).max()) or 1.0
    for _ in range(MAX_SWEEPS):
        largest = 0.0
        for effect in DESIGNS[design]:
            mean = _effect_mean(effect, residual, weights, weekday)
            residual = residual - mean
            largest = max(largest, float(np.abs(mean).max()))
        if largest <= 1e-11 * scale:
            return residual
    raise IdentificationError(f"Fixed effects '{design}' did not converge")


# --- Regression ----------------------------------------------------------------------------------


def _solve(
    outcome: FloatArray, regressors: FloatArray, weights: FloatArray, original: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Least squares on residuals. `original` is each regressor's variance before absorption."""
    weighted = regressors * weights
    gram = np.einsum("idhz,jdhz->ij", weighted, regressors)
    left = np.diag(gram) / np.broadcast_to(weights, outcome.shape).sum()
    # The first test catches rounding noise posing as variation, the second one collinearity.
    if (left <= 1e-10 * original).any() or np.linalg.cond(gram) > 1e12:
        raise IdentificationError("Price does not vary enough after removing the fixed effects")
    return np.linalg.solve(gram, np.einsum("idhz,dhz->i", weighted, outcome)), gram


def _day_weights(n_days: int, replicates: int, seed: int) -> FloatArray:
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(n_days, np.full(n_days, 1 / n_days), size=replicates)
    return draws.astype(np.float64)


def fit(
    sample: Sample,
    outcome: FloatArray,
    regressors: Mapping[str, FloatArray],
    design: str,
    config: ElasticityConfig,
    seed: int,
    weights: FloatArray | None = None,
    bootstrap: bool = True,
) -> Fit:
    """Weighted least squares with absorbed effects, zone-clustered errors and a day bootstrap."""
    base = np.ones((1, 1, 1)) if weights is None else weights
    names = list(regressors)

    def residualize(day_weight: FloatArray) -> tuple[FloatArray, FloatArray]:
        total = base * day_weight[:, None, None]
        y = absorb(outcome, total, design, sample.weekday)
        x = np.stack([absorb(regressors[n], total, design, sample.weekday) for n in names])
        return y, x

    n_days = outcome.shape[0]
    original = np.array([regressors[name].var() for name in names])
    y, x = residualize(np.ones(n_days))
    beta, gram = _solve(y, x, base, original)
    error = y - np.tensordot(beta, x, axes=1)
    scores = np.einsum("idhz,dhz->iz", x * base, error)
    clusters = int(sample.price_varies.sum())
    if clusters < 2:
        raise IdentificationError("Fewer than two zones change their price")
    inverse = np.linalg.inv(gram)
    covariance = inverse @ (scores @ scores.T) @ inverse * clusters / (clusters - 1)
    std_error = np.sqrt(np.diag(covariance))

    tail = (1 - config.confidence) / 2
    critical = float(stats.t.ppf(1 - tail, clusters - 1))
    low_high = np.column_stack([beta - critical * std_error, beta + critical * std_error])
    boot, unusable = low_high, 0
    if bootstrap:

        def redraw(day_weight: FloatArray) -> FloatArray | None:
            y_b, x_b = residualize(day_weight)
            try:
                return _solve(y_b, x_b, base * day_weight[:, None, None], original)[0]
            except IdentificationError:  # this draw left out every day that carries information
                return None

        with ThreadPoolExecutor(WORKERS) as pool:
            draws = list(pool.map(redraw, _day_weights(n_days, config.bootstrap_replicates, seed)))
        usable = [draw for draw in draws if draw is not None]
        unusable = len(draws) - len(usable)
        if len(usable) < MIN_USABLE_DRAWS * len(draws):
            raise IdentificationError(
                f"{unusable} of {len(draws)} bootstrap draws have no usable price variation"
            )
        boot = np.quantile(np.array(usable), [tail, 1 - tail], axis=0).T

    observations = int(np.count_nonzero(np.broadcast_to(base, outcome.shape)))
    leverage = np.einsum("dhz,dhz->z", x[0] * base, x[0])
    p_values = 2 * stats.t.sf(np.abs(beta / std_error), clusters - 1)
    return Fit(
        design=design,
        coefficients={
            name: Coefficient(
                estimate=float(beta[i]),
                std_error=float(std_error[i]),
                ci_clustered=(float(low_high[i, 0]), float(low_high[i, 1])),
                ci_bootstrap=(float(boot[i, 0]), float(boot[i, 1])),
                p_value=float(p_values[i]),
            )
            for i, name in enumerate(names)
        },
        observations=observations,
        clusters=clusters,
        effective_clusters=float(leverage.sum() ** 2 / (leverage**2).sum()),
        price_residual_sd=float(
            np.sqrt((x[0] ** 2 * base).sum() / np.broadcast_to(base, outcome.shape).sum())
        ),
        unusable_draws=unusable,
    )


def fit_ppml(
    sample: Sample,
    regressor: FloatArray,
    design: str,
    config: ElasticityConfig,
    seed: int,
) -> Fit:
    """Poisson pseudo-maximum likelihood. It keeps zero-demand hours and weights zones by size."""
    demand = sample.demand
    mu = (demand + demand.mean(axis=(0, 1), keepdims=True)) / 2
    eta = np.log(mu)
    beta = np.inf
    for _ in range(100):
        working = eta + (demand - mu) / mu
        y = absorb(working, mu, design, sample.weekday)
        x = absorb(regressor, mu, design, sample.weekday)
        updated = float((mu * x * y).sum() / (mu * x * x).sum())
        eta = working - (y - updated * x)
        mu = np.exp(eta)
        if abs(updated - beta) < 1e-10:
            break
        beta = updated
    else:
        raise IdentificationError("Poisson regression did not converge")
    # At the solution, one more weighted step reproduces the estimate. The bootstrap reweights days
    # in that step (a one-step bootstrap), which avoids refitting the model for every draw.
    working = eta + (demand - mu) / mu
    return fit(sample, working, {"log_price": regressor}, design, config, seed, weights=mu)


# --- Identification audit ------------------------------------------------------------------------


def price_variation_audit(sample: Sample) -> dict[str, Any]:
    """Which zones change price, and whether the price is just a function of the clock."""
    price, weekday = sample.price, sample.weekday
    varies, dynamic = sample.price_varies, sample.is_dynamic
    weekend = weekday >= 5

    def spread_within(groups: Sequence[BoolArray]) -> FloatArray:
        spreads = [np.ptp(price[rows], axis=0).max(axis=0) for rows in groups if rows.any()]
        return np.max(spreads, axis=0)

    fixed_by_hour = spread_within([np.ones_like(weekend)]) <= SCHEDULE_TOLERANCE
    fixed_by_day_type = spread_within([weekend, ~weekend]) <= SCHEDULE_TOLERANCE
    fixed_by_weekday = spread_within([weekday == day for day in range(7)]) <= SCHEDULE_TOLERANCE
    new_schedule = np.abs(np.diff(price, axis=0)).max(axis=1) > SCHEDULE_TOLERANCE
    swing = np.median(np.ptp(price, axis=1), axis=0)
    changing = varies & ~fixed_by_weekday
    return {
        "tolerance_cny": SCHEDULE_TOLERANCE,
        "zones": {
            "flagged_dynamic": int(dynamic.sum()),
            "price_varies": int(varies.sum()),
            "flagged_and_varies": int((dynamic & varies).sum()),
            "varies_but_not_flagged": int((varies & ~dynamic).sum()),
        },
        "median_daily_swing_cny": {
            "flagged": float(np.median(swing[dynamic])) if dynamic.any() else None,
            "unflagged_but_varying": (
                float(np.median(swing[varies & ~dynamic])) if (varies & ~dynamic).any() else None
            ),
        },
        "among_zones_that_vary": {
            "same_every_day": int((varies & fixed_by_hour).sum()),
            "differs_only_between_weekdays_and_weekends": int(
                (varies & fixed_by_day_type & ~fixed_by_hour).sum()
            ),
            "differs_only_by_day_of_week": int(
                (varies & fixed_by_weekday & ~fixed_by_day_type).sum()
            ),
            "changes_across_calendar_days": int(changing.sum()),
        },
        "zone_days_with_a_new_schedule": int(new_schedule[:, varies].sum()),
        "share_of_zone_days_with_a_new_schedule": float(new_schedule[:, varies].mean()),
    }


def clock_periods(sample: Sample) -> dict[str, list[int]]:
    """Hours when prices, and separately loads, are clearly above or below their daily mean."""
    dynamic = sample.is_dynamic if sample.is_dynamic.any() else np.ones_like(sample.is_dynamic)
    relative = sample.price / sample.price.mean(axis=(0, 1))
    price = relative[:, :, dynamic].mean(axis=(0, 2))
    load = sample.demand.sum(axis=(0, 2))
    load = load / load.mean()

    def hours(mask: BoolArray) -> list[int]:
        return [int(hour) for hour in np.flatnonzero(mask)]

    return {
        "price_peak": hours(price >= 1.10),
        "price_valley": hours(price <= 0.90),
        "load_peak": hours(load >= 1.20),
    }


# --- Decision ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class DemandResponse:
    """What the optimizer may assume about price response."""

    source: Literal["measured", "assumed_band"]
    own: tuple[float, float]
    adjacent_cross: tuple[float, float]

    def __post_init__(self) -> None:
        if not self.own[0] <= self.own[1] < 0:
            raise ValueError(f"Own-price elasticity must be negative, got {self.own}")
        if not 0 <= self.adjacent_cross[0] <= self.adjacent_cross[1]:
            raise ValueError(f"Shifting between hours cannot be negative: {self.adjacent_cross}")

    @property
    def middle(self) -> tuple[float, float]:
        """Centre of both bands: own-price elasticity and shifting to an adjacent hour."""
        return float(np.mean(self.own)), float(np.mean(self.adjacent_cross))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        return cls(data["source"], tuple(data["own"]), tuple(data["adjacent_cross"]))


def decide(
    strict: Coefficient | None,
    residual_sd: float,
    placebo_p_value: float | None,
    leave_one_out: tuple[float, float] | None,
    config: ElasticityConfig,
) -> tuple[DemandResponse, dict[str, bool]]:
    """Apply the four conditions of PLAN.md section 6. All must hold to use the estimate.

    None means that a step could not be identified at all, which also rules the estimate out.
    """
    band = DemandResponse("assumed_band", config.prior_own, config.prior_adjacent_cross)
    if strict is None or placebo_p_value is None or leave_one_out is None:
        return band, {"every_step_is_identified": False}
    low, high = strict.interval
    checks = {
        "every_step_is_identified": True,
        "negative_with_interval_below_zero": strict.estimate < 0 and high < 0,
        "enough_price_variation_left": residual_sd >= config.min_residual_sd,
        "placebo_finds_nothing": placebo_p_value >= 1 - config.confidence,
        "sign_survives_dropping_any_zone": leave_one_out[1] < 0,
    }
    if all(checks.values()):
        return DemandResponse("measured", (low, high), config.prior_adjacent_cross), checks
    return band, checks


def _leave_one_out(sample: Sample, outcome: FloatArray, regressor: FloatArray) -> dict[str, Any]:
    weights = np.ones((1, 1, 1))
    estimates = {}
    for zone in np.flatnonzero(sample.price_varies):
        keep = np.arange(outcome.shape[2]) != zone
        y = absorb(outcome[:, :, keep], weights, STRICT, sample.weekday)
        x = absorb(regressor[:, :, keep], weights, STRICT, sample.weekday)
        estimates[int(zone)] = float((x * y).sum() / (x * x).sum())
    values = np.array(list(estimates.values()))
    return {"min": float(values.min()), "max": float(values.max()), "zones_dropped": len(values)}


def _shifted(values: FloatArray, hours: int) -> FloatArray:
    """The value `hours` later, or earlier if negative. Callers drop the first and last day."""
    flat = values.reshape(-1, values.shape[2])
    return np.roll(flat, -hours, axis=0).reshape(values.shape)


def _attempt(name: str, run: Callable[[], Fit]) -> Fit | NotIdentified:
    """A model that cannot be identified is a finding, not a crash. It is logged and reported."""
    try:
        return run()
    except IdentificationError as error:
        log_event(logger, "not_identified", logging.WARNING, model=name, reason=str(error))
        return NotIdentified(str(error))


def _specifications(
    sample: Sample, periods: Mapping[str, list[int]], config: ElasticityConfig, seed: int
) -> dict[str, Fit | NotIdentified]:
    """The four specifications of PLAN.md section 6 and their variants."""
    n_days = len(sample.weekday)
    log_price = np.log(sample.price)
    log_demand = np.log(sample.demand + config.log_offsets[0])
    price = {"log_price": log_price}
    positive = (sample.demand > 0).astype(np.float64)
    log_positive = np.log(np.where(sample.demand > 0, sample.demand, 1.0))
    usual_demand = sample.demand.mean(axis=0)
    active = np.broadcast_to(usual_demand > 0, sample.demand.shape).astype(np.float64)
    relative_demand = np.divide(
        sample.demand, usual_demand, out=np.zeros_like(sample.demand), where=active > 0
    )
    inner = slice(1, n_days - 1)

    def in_hours(hours: list[int]) -> FloatArray:
        return np.isin(np.arange(24), hours).astype(np.float64)[None, :, None]

    def ols(y: FloatArray, x: Mapping[str, FloatArray], design: str, **options: Any) -> Fit:
        return fit(options.pop("sample", sample), y, x, design, config, seed, **options)

    runs: dict[str, Callable[[], Fit]] = {
        f"E1 log-log, demand + {offset:g}": lambda offset=offset: ols(  # type: ignore[misc]
            np.log(sample.demand + offset), price, LOOSE
        )
        for offset in config.log_offsets
    }
    runs |= {
        "E1 log-log, positive demand only": lambda: ols(
            log_positive, price, LOOSE, weights=positive
        ),
        "E1 Poisson (PPML)": lambda: fit_ppml(sample, log_price, LOOSE, config, seed),
        "E1-strict": lambda: ols(log_demand, price, STRICT),
        "E1-strict Poisson, robustness only": lambda: fit_ppml(
            sample, log_price, STRICT, config, seed
        ),
        "E2 interactions": lambda: ols(
            log_demand,
            {
                "log_price": log_price,
                "x price_peak_hours": log_price * in_hours(periods["price_peak"]),
                "x load_peak_hours": log_price * in_hours(periods["load_peak"]),
                "x cbd": log_price * sample.is_cbd,
            },
            LOOSE,
        ),
        "E3 earlier and later prices": lambda: ols(
            log_demand[inner],
            {"log_price": log_price[inner]}
            | {f"log_price {h:+d}h": _shifted(log_price, h)[inner] for h in (-2, -1, 1, 2)},
            LOOSE,
            sample=sample.keep_days(inner),
        ),
        "E4 linear, relative to zone mean": lambda: ols(
            sample.demand / sample.demand.mean(axis=(0, 1)),
            {"price": sample.price / sample.price.mean(axis=(0, 1))},
            LOOSE,
        ),
        "E4-strict linear, relative to zone-hour mean": lambda: ols(
            relative_demand,
            {"price": sample.price / sample.price.mean(axis=0)},
            STRICT,
            weights=active,
        ),
    }
    return {name: _attempt(name, run) for name, run in runs.items()}


def _placebo(sample: Sample, config: ElasticityConfig, seed: int) -> Fit | NotIdentified:
    """Tomorrow's price should not explain today's demand."""
    lead = config.placebo_lead_hours // 24
    early = slice(0, len(sample.weekday) - lead)
    log_price = np.log(sample.price)
    outcome = np.log(sample.demand[early] + config.log_offsets[0])
    regressors = {"log_price_tomorrow": log_price[lead:], "log_price": log_price[early]}
    return _attempt(
        "placebo",
        lambda: fit(sample.keep_days(early), outcome, regressors, STRICT, config, seed),
    )


def _ladder(sample: Sample, config: ElasticityConfig, seed: int) -> list[dict[str, Any]]:
    """How the price variation and the estimate shrink as the fixed effects get stricter."""
    outcome = np.log(sample.demand + config.log_offsets[0])
    regressors = {"log_price": np.log(sample.price)}
    steps: list[dict[str, Any]] = []
    for design in DESIGNS:

        def run(design: str = design) -> Fit:
            return fit(sample, outcome, regressors, design, config, seed, bootstrap=False)

        result = _attempt(f"ladder: {design}", run)
        step: dict[str, Any] = {"fixed_effects": design}
        if isinstance(result, NotIdentified):
            step |= result.as_dict()
        else:
            coefficient = result.coefficients["log_price"]
            step |= {
                "price_residual_sd": result.price_residual_sd,
                "effective_clusters": result.effective_clusters,
                "estimate": coefficient.estimate,
                "std_error": coefficient.std_error,
            }
        steps.append(step)
    return steps


def elasticity_report(panel: CityPanel, config: ElasticityConfig, seed: int) -> dict[str, Any]:
    """Run the audit and all four specifications, then apply the decision rule."""
    full = Sample.from_panel(panel)
    days = panel.days
    n_days = days.index(config.estimation_end) + 1
    sample = full.keep_days(slice(0, n_days))
    periods = clock_periods(sample)
    specs = _specifications(sample, periods, config, seed)
    placebo = _placebo(sample, config, seed)

    strict = specs["E1-strict"]
    leave_one_out: dict[str, Any] = {}
    if isinstance(strict, Fit):
        log_demand = np.log(sample.demand + config.log_offsets[0])
        leave_one_out = _leave_one_out(sample, log_demand, np.log(sample.price))
    response, checks = decide(
        strict.coefficients["log_price"] if isinstance(strict, Fit) else None,
        strict.price_residual_sd if isinstance(strict, Fit) else 0.0,
        placebo.coefficients["log_price_tomorrow"].p_value if isinstance(placebo, Fit) else None,
        (leave_one_out["min"], leave_one_out["max"]) if leave_one_out else None,
        config,
    )
    return {
        "sample": {
            "first_day": days[0],
            "last_day": days[n_days - 1],
            "days": n_days,
            "zones": panel.n_zones,
            "observations": int(sample.demand.size),
        },
        "price_variation": price_variation_audit(sample),
        "price_variation_all_days": price_variation_audit(full),
        "clock_periods": periods,
        "fixed_effect_ladder": _ladder(sample, config, seed),
        "fixed_effect_ladder_all_days": _ladder(full, config, seed),
        "specifications": {name: result.as_dict() for name, result in specs.items()},
        "placebo_tomorrows_price": placebo.as_dict(),
        "leave_one_zone_out": leave_one_out,
        # 2.8 standard errors: detected with 80% probability at the 5% level.
        "smallest_detectable_elasticity": (
            2.8 * strict.coefficients["log_price"].std_error if isinstance(strict, Fit) else None
        ),
        "decision": {
            "checks": checks,
            "source": response.source,
            "own": response.own,
            "adjacent_cross": response.adjacent_cross,
            "adjacent_cross_source": "assumed",
        },
        "caveats": [
            "E1 compares zones with different daily price shapes. It is an association, not a "
            "causal effect: operators may discount the hours when their drivers already charge.",
            "Prices may respond to demand. Nothing in this dataset is randomized.",
            "The placebo test has little power here, so passing it is weak evidence.",
            "The data covers one month, so slow adaptation to a new tariff is not visible.",
            "Shifting between hours is assumed in every case. E3 is reported as evidence only.",
        ],
    }
