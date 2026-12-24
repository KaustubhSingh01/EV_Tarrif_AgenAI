"""Price one day and store the tariff: python scripts/run_daily_job.py --date 2022-07-19"""

import argparse
import json
import logging
import sys
from datetime import date

from ev_tariff.config import load_config
from ev_tariff.daily import NotReadyError, run_daily_job
from ev_tariff.logging_utils import configure_logging, get_logger, log_event


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--date", type=date.fromisoformat, help="default: the day after the data")
    parser.add_argument("--mode", choices=("shadow", "publish"), default="shadow")
    parser.add_argument(
        "--force-fallback-test", action="store_true", help="skip the optimizer, use the fallback"
    )
    args = parser.parse_args()
    config = load_config(args.config)
    configure_logging(config.paths.logs_dir / "daily_job.log")
    try:
        summary = run_daily_job(config, args.date, args.mode, args.force_fallback_test)
    except NotReadyError as error:
        log_event(get_logger("cli"), "daily_job_refused", logging.ERROR, reason=str(error))
        return 1
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
