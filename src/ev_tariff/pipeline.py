"""The stages of the offline pipeline. Each one reads files, writes files and returns a summary."""

from typing import Any

from ev_tariff.artifacts import read_json, write_json
from ev_tariff.config import Config
from ev_tariff.data.ingest import (
    build_edges,
    build_hourly_panel,
    build_zone_metadata,
    load_raw,
    save_processed,
)
from ev_tariff.data.panel import CityPanel
from ev_tariff.data.quality import check_panel, quality_report
from ev_tariff.elasticity.estimate import (
    DemandResponse,
    Sample,
    clock_periods,
    elasticity_report,
)
from ev_tariff.forecasting.backtest import run_backtest
from ev_tariff.forecasting.neural import load_result
from ev_tariff.logging_utils import get_logger, log_event
from ev_tariff.simulation.benchmark import STOCHASTIC, run_benchmark
from ev_tariff.simulation.window import ForecastArchive

QUALITY_REPORT = "data_quality_report.json"
ELASTICITY_REPORT = "elasticity_report.json"
FORECAST_REPORT = "forecast_report.json"
PREDICTIONS_FILE = "forecast_predictions.parquet"
BENCHMARK_REPORT = "optimization_benchmark.json"
PARETO_FILE = "optimization_pareto.csv"
TARIFFS_FILE = "policy_tariffs.parquet"
FORECASTER_DIR = "forecaster"

logger = get_logger("pipeline")


def run_ingest(config: Config) -> dict[str, Any]:
    raw = load_raw(config.paths.raw_dir, config.data)
    panel = build_hourly_panel(raw, config.data)
    check_panel(panel, config.data.expected_zones, config.data.expected_hours)
    zones = build_zone_metadata(raw, panel, config.data)
    report = quality_report(raw, panel, zones, config.data)
    report["processed_sha256"] = save_processed(
        config.paths.processed_dir, panel, zones, build_edges(raw)
    )
    write_json(config.paths.artifacts_dir / QUALITY_REPORT, report)
    log_event(logger, "ingest_done", rows=len(panel), zones=len(zones))
    return report


def run_elasticity(config: Config) -> dict[str, Any]:
    panel = CityPanel.load(config.paths.processed_dir)
    report = elasticity_report(panel, config.elasticity, config.seed)
    write_json(config.paths.artifacts_dir / ELASTICITY_REPORT, report)
    decision = report["decision"]
    log_event(logger, "elasticity_done", source=decision["source"], own=decision["own"])
    return report


def run_forecast(config: Config) -> dict[str, Any]:
    panel = CityPanel.load(config.paths.processed_dir)
    artifacts = config.paths.artifacts_dir
    before_holdout = panel.before(config.forecast.holdout[0])
    backtest = run_backtest(
        panel,
        config.forecast,
        config.seed,
        periods=clock_periods(Sample.from_panel(before_holdout)),
        neural=load_result(before_holdout, config.forecast, artifacts),
    )
    report = backtest.report
    backtest.forecaster.save(artifacts / FORECASTER_DIR)
    backtest.predictions.to_parquet(artifacts / PREDICTIONS_FILE, index=False)
    write_json(artifacts / FORECAST_REPORT, report)
    winner = report["winner"]
    log_event(
        logger,
        "forecast_done",
        winner=winner,
        tuning_wape=report["tuning"]["scores"][winner]["wape"],
        holdout_wape=report["holdout"]["scores"][winner]["wape"],
        gate_passed=report["tuning"]["verdict"]["passed"],
    )
    return report


def load_demand_response(config: Config) -> DemandResponse:
    """The price response chosen by the elasticity stage."""
    decision = read_json(config.paths.artifacts_dir / ELASTICITY_REPORT)["decision"]
    return DemandResponse(
        source=decision["source"],
        own=tuple(decision["own"]),
        adjacent_cross=tuple(decision["adjacent_cross"]),
    )


def run_optimize(config: Config, workers: int = 1) -> dict[str, Any]:
    panel = CityPanel.load(config.paths.processed_dir)
    artifacts = config.paths.artifacts_dir
    benchmark = run_benchmark(
        panel,
        ForecastArchive.load(artifacts / PREDICTIONS_FILE, panel.n_zones),
        load_demand_response(config),
        config,
        workers,
    )
    report = benchmark.report
    write_json(artifacts / BENCHMARK_REPORT, report)
    benchmark.pareto.to_csv(
        artifacts / PARETO_FILE, index=False, encoding="utf-8", lineterminator="\n"
    )
    benchmark.tariffs.to_parquet(artifacts / TARIFFS_FILE, index=False)
    flagship = report["policies"][STOCHASTIC]
    log_event(
        logger,
        "optimize_done",
        operating_value_vs_historical_pct=flagship["operating_value_vs_historical_actual_pct"],
        regret_cny=flagship["regret_cny"],
        gate_passed=report["gate"]["passed"],
    )
    return report
