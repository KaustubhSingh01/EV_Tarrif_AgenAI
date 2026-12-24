"""Run the offline pipeline: python scripts/run_pipeline.py --stages ingest"""

import argparse
import sys
import time
from collections.abc import Callable
from typing import Any

from ev_tariff import pipeline
from ev_tariff.artifacts import use_run
from ev_tariff.config import Config, load_config
from ev_tariff.logging_utils import configure_logging, get_logger, log_event

STAGES: dict[str, Callable[[Config], dict[str, Any]]] = {
    "ingest": pipeline.run_ingest,
    "elasticity": pipeline.run_elasticity,
    "forecast": pipeline.run_forecast,
    "optimize": pipeline.run_optimize,
    "bundle": pipeline.run_bundle,
    "dashboard": pipeline.run_dashboard,
    "readme": pipeline.run_readme,
}
ON_REQUEST = ("readme",)  # changes a tracked file, so it runs only when named


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml")
    usual = [name for name in STAGES if name not in ON_REQUEST]
    parser.add_argument(
        "--stages", nargs="+", choices=STAGES, default=usual, help="default: all except readme"
    )
    parser.add_argument("--workers", type=int, default=4, help="processes for the benchmark")
    parser.add_argument("--use-run", metavar="RUN_ID", help="only go back to an earlier saved run")
    args = parser.parse_args()
    config = load_config(args.config)
    configure_logging(config.paths.logs_dir / "pipeline.log")
    logger = get_logger("cli")
    if args.use_run:
        run = use_run(config.paths.artifacts_dir, args.use_run)
        log_event(logger, "run_selected", run_id=run.run_id)
        return 0
    for name in args.stages:
        started = time.perf_counter()
        if name == "optimize":
            pipeline.run_optimize(config, args.workers)
        else:
            STAGES[name](config)
        log_event(logger, "stage_ok", stage=name, seconds=round(time.perf_counter() - started, 1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
