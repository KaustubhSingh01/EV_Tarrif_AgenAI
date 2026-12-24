"""Run the offline pipeline: python scripts/run_pipeline.py --stages ingest"""

import argparse
import sys
import time
from collections.abc import Callable
from typing import Any

from ev_tariff import pipeline
from ev_tariff.config import Config, load_config
from ev_tariff.logging_utils import configure_logging, get_logger, log_event

STAGES: dict[str, Callable[[Config], dict[str, Any]]] = {
    "ingest": pipeline.run_ingest,
    "elasticity": pipeline.run_elasticity,
    "forecast": pipeline.run_forecast,
    "optimize": pipeline.run_optimize,
    "bundle": pipeline.run_bundle,
    "dashboard": pipeline.run_dashboard,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    parser.add_argument("--workers", type=int, default=4, help="processes for the benchmark")
    args = parser.parse_args()
    config = load_config(args.config)
    configure_logging(config.paths.logs_dir / "pipeline.log")
    logger = get_logger("cli")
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
