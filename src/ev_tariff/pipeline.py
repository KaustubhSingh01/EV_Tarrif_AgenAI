"""The stages of the offline pipeline. Each one reads files, writes files and returns a summary."""

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ev_tariff.artifacts import (
    BENCHMARK_REPORT,
    DASHBOARD_FILE,
    ELASTICITY_REPORT,
    FORECAST_REPORT,
    FORECASTER_DIR,
    INPUT_REFERENCE,
    PARETO_FILE,
    PREDICTIONS_FILE,
    QUALITY_REPORT,
    TARIFFS_FILE,
    ArtifactError,
    code_state,
    library_versions,
    load_run,
    read_json,
    save_run,
    sha256_file,
    write_json,
)
from ev_tariff.config import Config, repo_root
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
from ev_tariff.features.build import day_table
from ev_tariff.forecasting.backtest import run_backtest
from ev_tariff.forecasting.models import Forecaster
from ev_tariff.forecasting.neural import load_result
from ev_tariff.forecasting.splits import day_range
from ev_tariff.logging_utils import get_logger, log_event
from ev_tariff.monitoring.drift import input_reference
from ev_tariff.reporting.dashboard import write_dashboard
from ev_tariff.reporting.readme_tables import write_readme
from ev_tariff.simulation.benchmark import FLAT, HISTORICAL, STOCHASTIC, run_benchmark
from ev_tariff.simulation.window import ForecastArchive

REPORTS = (QUALITY_REPORT, ELASTICITY_REPORT, FORECAST_REPORT, BENCHMARK_REPORT)

logger = get_logger("pipeline")


def _save_report(config: Config, name: str, report: dict[str, Any]) -> None:
    """Every report carries the digest of the configuration that produced it."""
    write_json(config.paths.artifacts_dir / name, {"config_digest": config.digest()} | report)


def run_ingest(config: Config) -> dict[str, Any]:
    raw = load_raw(config.paths.raw_dir, config.data)
    panel = build_hourly_panel(raw, config.data)
    check_panel(panel, config.data.expected_zones, config.data.expected_hours)
    zones = build_zone_metadata(raw, panel, config.data)
    report = quality_report(raw, panel, zones, config.data)
    report["processed_sha256"] = save_processed(
        config.paths.processed_dir, panel, zones, build_edges(raw)
    )
    _save_report(config, QUALITY_REPORT, report)
    log_event(logger, "ingest_done", rows=len(panel), zones=len(zones))
    return report


def run_elasticity(config: Config) -> dict[str, Any]:
    panel = CityPanel.load(config.paths.processed_dir)
    report = elasticity_report(panel, config.elasticity, config.seed)
    _save_report(config, ELASTICITY_REPORT, report)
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
    _save_report(config, FORECAST_REPORT, report)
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


def run_optimize(config: Config, workers: int = 1) -> dict[str, Any]:
    panel = CityPanel.load(config.paths.processed_dir)
    artifacts = config.paths.artifacts_dir
    benchmark = run_benchmark(
        panel,
        ForecastArchive.load(artifacts / PREDICTIONS_FILE, panel.n_zones),
        DemandResponse.from_dict(read_json(artifacts / ELASTICITY_REPORT)["decision"]),
        config,
        workers,
    )
    report = benchmark.report
    _save_report(config, BENCHMARK_REPORT, report)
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


def run_bundle(config: Config) -> dict[str, Any]:
    """Save the model and its reports as one run. Everything after this reads only from runs.

    A run is refused if a report comes from another configuration, if the processed data changed
    after they were checked, or if a gate has not passed.
    """
    artifacts, digest = config.paths.artifacts_dir, config.digest()
    reports = {name: read_json(artifacts / name) for name in REPORTS}
    stale = [name for name, report in reports.items() if report.get("config_digest") != digest]
    if stale:
        raise ArtifactError(f"Made with another configuration, run again: {', '.join(stale)}")
    quality, forecast, benchmark = (
        reports[name] for name in (QUALITY_REPORT, FORECAST_REPORT, BENCHMARK_REPORT)
    )
    for name, expected in quality["processed_sha256"].items():
        if sha256_file(config.paths.processed_dir / name) != expected:
            raise ArtifactError(f"{name} changed after it was checked")
    gates = {
        "forecast": forecast["tuning"]["verdict"]["passed"],
        "optimization": benchmark["gate"]["passed"],
    }
    if not all(gates.values()):
        raise ArtifactError(f"A run is saved only after every gate has passed: {gates}")

    forecaster = Forecaster.load(artifacts / FORECASTER_DIR)
    panel = CityPanel.load(config.paths.processed_dir).before(config.forecast.holdout[0])
    training = day_range(config.forecast.train_start, forecaster.trained_through)
    write_json(artifacts / INPUT_REFERENCE, input_reference(day_table(panel, training)))

    names = (*REPORTS, PREDICTIONS_FILE, INPUT_REFERENCE, PARETO_FILE, TARIFFS_FILE)
    models = sorted((artifacts / FORECASTER_DIR).iterdir())
    created = datetime.now(UTC)
    scores, winner = forecast["holdout"]["scores"], forecast["winner"]
    gains = benchmark["random_worlds"]["policies"][STOCHASTIC]["gain_pct"]
    run = save_run(
        artifacts,
        run_id=f"{created:%Y%m%dT%H%M%SZ}-{digest[:8]}",
        files={name: artifacts / name for name in names}
        | {f"{FORECASTER_DIR}/{path.name}": path for path in models},
        details={
            "created_utc": created.isoformat(timespec="seconds"),
            **code_state(repo_root()),
            "config_digest": digest,
            "config": config.model_dump(mode="json", exclude={"paths"}),
            "dataset": quality["dataset"],
            "processed_sha256": quality["processed_sha256"],
            "versions": library_versions(),
            "trained_through": forecaster.trained_through,
            "inputs": forecast["inputs"],
            "gates": gates,
            "metrics": {
                "backtest_wape": forecast["tuning"]["scores"][winner]["wape"],
                "holdout_wape": scores[winner]["wape"],
                "holdout_rmse_kwh": scores[winner]["rmse"],
                "interval_coverage": forecast["holdout"]["intervals"]["calibrated"]["coverage"],
                "operating_value_gain_pct": {
                    reference: gains[f"operating_value_vs_{reference}"]
                    for reference in (HISTORICAL, FLAT)
                },
            },
        },
    )
    log_event(logger, "run_saved", run_id=run.run_id, files=len(run.manifest["files"]))
    return run.manifest


def run_dashboard(config: Config) -> dict[str, Any]:
    """Build the HTML report from the latest run."""
    artifacts = config.paths.artifacts_dir
    run = load_run(artifacts)
    path = write_dashboard(run, artifacts / DASHBOARD_FILE)
    log_event(logger, "dashboard_written", run_id=run.run_id, kilobytes=path.stat().st_size // 1024)
    return {"run_id": run.run_id, "path": path}


def run_readme(config: Config, path: Path | None = None) -> dict[str, Any]:
    """Write the results of the latest run into the README.

    It changes a tracked file, so the command line runs it only when asked.
    """
    run = load_run(config.paths.artifacts_dir)
    path = write_readme(run, path or repo_root() / "readme.md")
    log_event(logger, "readme_written", run_id=run.run_id, path=path.name)
    return {"run_id": run.run_id, "path": path}
