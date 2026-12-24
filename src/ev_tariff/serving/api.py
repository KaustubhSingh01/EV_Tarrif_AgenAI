"""Read-only HTTP API over the stored tariffs."""

import json
from collections.abc import Awaitable, Callable
from datetime import date
from typing import Annotated, Any, Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi import Path as InPath
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from ev_tariff import __version__
from ev_tariff.artifacts import ArtifactError, load_run
from ev_tariff.config import Config, load_config
from ev_tariff.logging_utils import get_logger, log_event
from ev_tariff.serving.store import DATABASE, Mode, TariffStore

logger = get_logger("api")

Price = Annotated[float, Field(gt=0, description="CNY per kWh")]
Energy = Annotated[float | None, Field(ge=0, description="kWh in this hour")]


class Reply(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Health(Reply):
    status: Literal["ok"]
    edition: str
    version: str


class Ready(Reply):
    ready: bool
    latest_published_day: date | None
    model_run: str | None
    problems: list[str]


class HourTariff(Reply):
    hour: Annotated[int, Field(ge=0, le=23)]
    price: Price
    reference_price: Price
    forecast_kwh: Energy
    low_kwh: Energy
    high_kwh: Energy
    expected_kwh: Annotated[float | None, Field(description="kWh at the new price")]
    limit_kw: Annotated[float, Field(ge=0)]


class ZoneTariff(Reply):
    zone_id: int
    day: date
    mode: Mode
    currency: Literal["CNY"]
    timezone: str
    fallback_triggered: bool
    solver_status: str
    average_price: Price
    hours: Annotated[list[HourTariff], Field(min_length=24, max_length=24)]


class CitySummary(Reply):
    day: date
    mode: Mode
    zones: int
    fallback_triggered: bool
    fallback_reason: str | None
    solver_status: str
    solve_seconds: float
    model_run: str | None
    average_price: Price
    lowest_price: Price
    highest_price: Price
    average_price_by_hour: Annotated[list[float], Field(min_length=24, max_length=24)]
    expected_energy_kwh: float | None
    expected_average_price_paid: float | None
    zone_hours_expected_over_limit: int | None


class Metrics(Reply):
    jobs: int
    fallback_rate: float | None
    solve_seconds_p95: float | None
    latest_job_day: date | None
    latest_job_mode: Mode | None
    alerts: list[dict[str, Any]]
    monitoring: dict[str, Any] | None


class ErrorReply(Reply):
    detail: str


NOT_FOUND: dict[int | str, dict[str, Any]] = {404: {"model": ErrorReply}}
Day = Annotated[date | None, Query(alias="date", description="Tariff day. Default: the latest")]


def create_app(config: Config | None = None) -> FastAPI:
    settings = config or load_config()
    artifacts = settings.paths.artifacts_dir
    app = FastAPI(
        title="EV Tariff Optimization - Remastered",
        version=__version__,
        description="Day-ahead charging tariffs per zone and hour. Read-only.",
    )

    @app.middleware("http")
    async def hide_errors(request: Request, call_next: Callable[[Request], Awaitable[Any]]) -> Any:
        """Unexpected errors are logged in full. The caller only learns that something failed."""
        try:
            return await call_next(request)
        except Exception:
            logger.exception("request_failed", extra={"fields": {"path": request.url.path}})
            return JSONResponse({"detail": "Internal error"}, status_code=500)

    def store() -> TariffStore:
        try:
            return TariffStore(artifacts / DATABASE, read_only=True)
        except FileNotFoundError:
            raise HTTPException(503, "No tariff has been stored yet") from None

    def chosen_day(tariffs: TariffStore, day: date | None, mode: Mode) -> date:
        found = day or tariffs.latest_day(mode)
        if found is None:
            raise HTTPException(404, f"No tariff is stored in {mode} mode")
        return found

    @app.get("/health")
    def health() -> Health:
        """The process is running."""
        return Health(status="ok", edition=settings.edition, version=__version__)

    @app.get("/ready", responses={503: {"model": Ready}})
    def ready() -> Any:
        """The model files are intact and at least one tariff is published."""
        problems, latest, run_id = [], None, None
        try:
            run_id = load_run(artifacts).run_id
        except ArtifactError as error:
            log_event(logger, "model_run_not_ready", reason=str(error))
            problems.append("no intact model run")
        if (artifacts / DATABASE).is_file():
            latest = TariffStore(artifacts / DATABASE, read_only=True).latest_day("publish")
        if latest is None:
            problems.append("no published tariff")
        reply = Ready(
            ready=not problems, latest_published_day=latest, model_run=run_id, problems=problems
        )
        if problems:
            return JSONResponse(reply.model_dump(mode="json"), status_code=503)
        return reply

    @app.get("/tariffs/summary", responses=NOT_FOUND)
    def summary(day: Day = None, mode: Mode = "publish") -> CitySummary:
        """The whole city on one day."""
        tariffs = store()
        wanted = chosen_day(tariffs, day, mode)
        frame = tariffs.day(wanted, mode)
        if frame.empty:
            raise HTTPException(404, f"No tariff is stored for {wanted} in {mode} mode")
        job = tariffs.job(int(frame["job_id"].iloc[0]))
        expected = frame["expected_kwh"].to_numpy(dtype=np.float64)
        known = bool(np.isfinite(expected).all())
        price = frame["price"].to_numpy()
        return CitySummary(
            day=wanted,
            mode=mode,
            zones=int(frame["zone_id"].nunique()),
            fallback_triggered=bool(job["fallback_triggered"]),
            fallback_reason=job["fallback_reason"],
            solver_status=job["solver_status"],
            solve_seconds=job["solve_seconds"],
            model_run=job["model_run"],
            average_price=float(price.mean()),
            lowest_price=float(price.min()),
            highest_price=float(price.max()),
            average_price_by_hour=frame.groupby("hour")["price"].mean().tolist(),
            expected_energy_kwh=float(expected.sum()) if known else None,
            expected_average_price_paid=(
                float((price * expected).sum() / expected.sum()) if known else None
            ),
            zone_hours_expected_over_limit=(
                int((expected > frame["limit_kw"].to_numpy()).sum()) if known else None
            ),
        )

    @app.get("/tariffs/{zone_id}", responses=NOT_FOUND)
    def zone_tariff(
        zone_id: Annotated[int, InPath(ge=0)], day: Day = None, mode: Mode = "publish"
    ) -> ZoneTariff:
        """24 hourly prices for one zone."""
        tariffs = store()
        wanted = chosen_day(tariffs, day, mode)
        rows = tariffs.zone_day(wanted, mode, zone_id)
        if not rows:
            raise HTTPException(404, f"No tariff for zone {zone_id} on {wanted} in {mode} mode")
        job = tariffs.job(rows[0]["job_id"])
        return ZoneTariff(
            zone_id=zone_id,
            day=wanted,
            mode=mode,
            currency="CNY",
            timezone=settings.data.timezone,
            fallback_triggered=bool(job["fallback_triggered"]),
            solver_status=job["solver_status"],
            average_price=float(np.mean([row["price"] for row in rows])),
            hours=[
                HourTariff(**{name: row[name] for name in HourTariff.model_fields}) for row in rows
            ],
        )

    @app.get("/metrics")
    def metrics() -> Metrics:
        """Job health and the checks that ran after the latest job."""
        jobs = store().recent_jobs(settings.operations.job_history)
        if not jobs:
            raise HTTPException(503, "No job has run yet")
        latest = jobs[0]
        monitoring = json.loads(latest["monitoring"]) if latest["monitoring"] else None
        return Metrics(
            jobs=len(jobs),
            fallback_rate=float(np.mean([job["fallback_triggered"] for job in jobs])),
            solve_seconds_p95=float(np.quantile([job["solve_seconds"] for job in jobs], 0.95)),
            latest_job_day=latest["day"],
            latest_job_mode=latest["mode"],
            alerts=monitoring["alerts"] if monitoring else [],
            monitoring=monitoring,
        )

    return app
