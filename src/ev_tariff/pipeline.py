"""The stages of the offline pipeline. Each one reads files, writes files and returns a summary."""

from typing import Any

from ev_tariff.artifacts import write_json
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
from ev_tariff.elasticity.estimate import Sample, clock_periods, elasticity_report
from ev_tariff.forecasting.backtest import run_backtest
from ev_tariff.forecasting.neural import load_result
from ev_tariff.logging_utils import get_logger, log_event

QUALITY_REPORT = "data_quality_report.json"
ELASTICITY_REPORT = "elasticity_report.json"
FORECAST_REPORT = "forecast_report.json"
PREDICTIONS_FILE = "forecast_predictions.parquet"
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
