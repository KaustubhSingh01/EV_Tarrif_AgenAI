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
from ev_tariff.elasticity.estimate import elasticity_report
from ev_tariff.logging_utils import get_logger, log_event

QUALITY_REPORT = "data_quality_report.json"
ELASTICITY_REPORT = "elasticity_report.json"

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
