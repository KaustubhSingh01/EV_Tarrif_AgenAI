"""The daily job: forecast one day, price it, store the tariff and check that all is well.

The model, the optimizer and its settings are the ones the benchmark scored. Run for the benchmark
days in order, this job gives the same tariffs.

If the forecast or the optimizer fails, the time-of-use tariff is stored instead, with the reason.
If yesterday's prices are missing, nothing is stored: without them no price rule can be checked.
"""

import logging
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta
from typing import Any

import numpy as np

from ev_tariff.artifacts import (
    ELASTICITY_REPORT,
    FORECAST_REPORT,
    FORECASTER_DIR,
    INPUT_REFERENCE,
    PREDICTIONS_FILE,
    load_run,
    read_json,
)
from ev_tariff.config import Config
from ev_tariff.data.panel import CityPanel, FloatArray
from ev_tariff.elasticity.estimate import DemandResponse
from ev_tariff.features.build import (
    HOURS_PER_DAY,
    MIN_HISTORY_DAYS,
    RECENT_MEAN,
    DayTable,
    actual_demand,
    day_table,
)
from ev_tariff.forecasting.models import Forecaster
from ev_tariff.logging_utils import get_logger, log_event
from ev_tariff.monitoring.drift import (
    Check,
    RecentForecasts,
    forecast_checks,
    input_check,
    input_drift,
    job_checks,
    load_check,
    summarize,
)
from ev_tariff.optimization.formulation import TariffProblem
from ev_tariff.optimization.guardrails import Decision, publishable_tariff, with_solver
from ev_tariff.optimization.policies import (
    DayContext,
    PriceContext,
    Settings,
    price_context,
    tariff_problem,
    time_of_use_tariff,
)
from ev_tariff.optimization.robust import DayForecast
from ev_tariff.optimization.rules import Yesterday
from ev_tariff.serving.store import DATABASE, Job, Mode, TariffStore
from ev_tariff.simulation.evaluator import World
from ev_tariff.simulation.window import ForecastArchive

ONE_DAY = timedelta(days=1)

logger = get_logger("daily")


class NotReadyError(RuntimeError):
    """This day cannot be priced at all, not even with the fallback tariff."""


class ForcedFallbackError(RuntimeError):
    """Raised on purpose to test the fallback."""


@dataclass(frozen=True)
class Outlook:
    """What a verified model run says about the day."""

    run_id: str
    forecaster: Forecaster
    table: DayTable
    forecast: DayForecast
    low: FloatArray  # calibrated interval, hours by zones
    high: FloatArray
    errors: FloatArray  # standardized errors of earlier models
    response: DemandResponse
    input_reference: dict[str, Any]
    backtest_wape: float


def _by_hour(values: FloatArray | None) -> FloatArray:
    """One value per table row to hours by zones. A forecast with gaps is not used at all."""
    if values is None or not np.isfinite(values).all():
        raise ValueError("The forecast has missing values")
    return values.reshape(HOURS_PER_DAY, -1)


def look_ahead(config: Config, history: CityPanel, day: date) -> Outlook:
    """Load the latest model run, check its files and forecast the day."""
    run = load_run(config.paths.artifacts_dir)
    forecaster = Forecaster.load(run.folder / FORECASTER_DIR)
    if day <= forecaster.trained_through:
        raise NotReadyError(
            f"The model was trained on data up to {forecaster.trained_through}, so it cannot"
            f" price {day} honestly"
        )
    table = day_table(history, [day])
    made = forecaster.predict(table)
    parts = (made.point, made.raw_low, made.raw_high, made.level)
    archive = ForecastArchive.load(run.folder / PREDICTIONS_FILE, history.n_zones)
    report = read_json(run.folder / FORECAST_REPORT)
    return Outlook(
        run_id=run.run_id,
        forecaster=forecaster,
        table=table,
        forecast=DayForecast(*(_by_hour(part) for part in parts)),
        low=_by_hour(made.low),
        high=_by_hour(made.high),
        errors=archive.errors_before(
            forecaster.trained_through + ONE_DAY, config.pricing.optimizer.error_trim
        ),
        response=DemandResponse.from_dict(read_json(run.folder / ELASTICITY_REPORT)["decision"]),
        input_reference=read_json(run.folder / INPUT_REFERENCE),
        backtest_wape=report["tuning"]["scores"][report["winner"]]["wape"],
    )


def known_prices(
    config: Config, history: CityPanel, day: date, mode: Mode, store: TariffStore
) -> tuple[PriceContext, date]:
    """Price rules and limits for the day, and since when the optimizer has been in charge.

    A tariff stored for the day before is continued. Otherwise this is the first day, and the job
    starts from the prices that were really posted.
    """
    previous = store.previous(day - ONE_DAY, mode, history.zone_ids)
    takeover = previous.takeover if previous else day
    context = price_context(history, day, takeover, config.pricing)
    if previous:
        context = replace(context, yesterday=Yesterday.of(previous.price))
    return context, takeover


def decide(
    config: Config,
    known: PriceContext,
    outlook: Outlook | None,
    failure: Exception | None,
    force_fallback: bool,
) -> Decision:
    pricing = config.pricing

    def make_problem() -> TariffProblem:
        if force_fallback:
            raise ForcedFallbackError("requested with --force-fallback-test")
        if outlook is None:
            raise failure or RuntimeError("no forecast")
        context = DayContext(**vars(known), forecast=outlook.forecast, errors=outlook.errors)
        settings = Settings.deployed(pricing)
        return tariff_problem(context, settings, pricing, outlook.response, True, config.seed)

    return publishable_tariff(
        make_problem,
        fallback=time_of_use_tariff(known).price,
        rules=known.rules,
        yesterday=known.yesterday,
        solver=with_solver(pricing.optimizer.solver, pricing.optimizer.time_limit_seconds),
        label=str(known.day),
    )


def recent_forecasts(
    config: Config, history: CityPanel, day: date, outlook: Outlook
) -> RecentForecasts | None:
    """Rerun the deployed model on recent days it was not trained on."""
    earliest = max(
        outlook.forecaster.trained_through + ONE_DAY,
        day - config.operations.recent_days * ONE_DAY,
    )
    days = [known for known in history.days if known >= earliest]
    if not days:
        return None
    table = day_table(history, days)
    return RecentForecasts(
        days=len(days),
        actual=actual_demand(history, days),
        forecast=outlook.forecaster.predict(table),
        baseline=table.baselines[RECENT_MEAN],
    )


def run_daily_job(
    config: Config, day: date | None, mode: Mode, force_fallback: bool = False
) -> dict[str, Any]:
    """Price one day and return a summary. By default, the day after the data end."""
    panel = CityPanel.load(config.paths.processed_dir)
    day = day or panel.days[-1] + ONE_DAY
    history = panel.before(day)
    if history.n_hours < MIN_HISTORY_DAYS * HOURS_PER_DAY or history.days[-1] != day - ONE_DAY:
        raise NotReadyError(
            f"Pricing {day} needs prices and demand for at least the {MIN_HISTORY_DAYS} days"
            f" before it. The data cover {panel.days[0]} to {panel.days[-1]}"
        )
    outlook: Outlook | None = None
    failure: Exception | None = None
    try:
        outlook = look_ahead(config, history, day)
    except NotReadyError:
        raise
    except Exception as error:  # noqa: BLE001 - becomes the stored reason for the fallback tariff
        failure = error
        log_event(logger, "forecast_failed", logging.ERROR, day=day, reason=repr(error))

    store = TariffStore(config.paths.artifacts_dir / DATABASE)
    known, takeover = known_prices(config, history, day, mode, store)
    decision = decide(config, known, outlook, failure, force_fallback)
    expected = None
    columns: dict[str, FloatArray | None] = {
        "price": decision.price,
        "reference_price": known.reference,
        "limit_kw": known.limit,
    }
    if outlook is not None:
        point = outlook.forecast.point
        world = World.uniform(point, known.reference, *outlook.response.middle)
        expected = world.demand(decision.price)
        columns |= {
            "forecast_kwh": point,
            "low_kwh": outlook.low,
            "high_kwh": outlook.high,
            "expected_kwh": expected,
        }
    job = Job(
        day=day,
        mode=mode,
        takeover=takeover,
        created_utc=datetime.now(UTC).isoformat(timespec="seconds"),
        model_run=outlook.run_id if outlook else None,
        solver_status=decision.status,
        fallback_triggered=decision.fallback_triggered,
        fallback_reason=decision.reason,
        solve_seconds=decision.solve_seconds,
    )
    job_id = store.save(job, history.zone_ids, columns)

    limits = config.operations.alerts
    recent = recent_forecasts(config, history, day, outlook) if outlook else None
    drift = input_drift(outlook.input_reference, outlook.table) if outlook else None
    checks: list[Check] = [
        *forecast_checks(recent, outlook.backtest_wape if outlook else None, limits),
        input_check(drift, limits),
        *job_checks(store.recent_jobs(config.operations.job_history), limits),
        load_check(expected, known.limit, history.zone_ids, limits),
    ]
    monitoring = summarize(checks, label=f"{day} {mode}")
    store.save_monitoring(job_id, monitoring)
    summary: dict[str, Any] = {
        "job_id": job_id,
        "day": day,
        "mode": mode,
        "takeover": takeover,
        "model_run": job.model_run,
        "zones": history.n_zones,
        "prices": int(decision.price.size),
        "solver_status": decision.status,
        "fallback_triggered": decision.fallback_triggered,
        "fallback_reason": decision.reason,
        "solve_seconds": round(decision.solve_seconds, 2),
        "average_price": float(np.mean(decision.price)),
        "expected_energy_kwh": None if expected is None else float(expected.sum()),
        "alerts": [alert["check"] for alert in monitoring["alerts"]],
    }
    log_event(logger, "daily_job_done", **summary)
    return summary
