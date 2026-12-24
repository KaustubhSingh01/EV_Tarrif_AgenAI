"""Files exchanged with rung 4, which scripts/neural_rung.py trains in a separate environment."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ev_tariff.config import ForecastConfig
from ev_tariff.data.panel import CityPanel, FloatArray
from ev_tariff.features.build import RECENT_MEAN, ZONE_COLUMN, actual_demand, day_table
from ev_tariff.forecasting.splits import day_range, tuning_folds
from ev_tariff.logging_utils import get_logger, log_event

INPUT_FILE = "neural_input.npz"
OUTPUT_FILE = "neural_predictions.npz"

logger = get_logger("neural")


@dataclass(frozen=True)
class NeuralResult:
    status: str  # "scored", "not run" or "stale"
    predicted: FloatArray | None = None  # every scored hour of the tuning folds, by zone
    details: dict[str, Any] | None = None


def build_input(panel: CityPanel, config: ForecastConfig) -> dict[str, np.ndarray]:
    folds = tuning_folds(config)
    days = day_range(config.train_start, folds[-1].score[-1])
    table = day_table(panel, days)
    shape = (len(days) * 24, panel.n_zones)
    names = [name for name in table.names if name not in (ZONE_COLUMN, "hour")]
    base = table.baselines[RECENT_MEAN]
    arrays = {
        "features": np.stack([table.column(name).reshape(shape) for name in names], axis=-1),
        "target": ((actual_demand(panel, days) - base) / table.level).reshape(shape),
        "base": base.reshape(shape),
        "level": table.level.reshape(shape),
        # First hour and number of hours to score. Training stops at the first hour.
        "folds": np.array([[days.index(f.score[0]) * 24, len(f.score) * 24] for f in folds]),
    }
    digest = hashlib.sha256()
    for values in arrays.values():
        digest.update(values.tobytes())
    return arrays | {"digest": np.array(digest.hexdigest())}


def load_result(panel: CityPanel, config: ForecastConfig, artifacts_dir: Path) -> NeuralResult:
    """Predictions made from exactly the current inputs. Anything else is logged and ignored."""
    path = artifacts_dir / OUTPUT_FILE
    if not path.is_file():
        log_event(logger, "neural_rung_not_run", expected=path.name)
        return NeuralResult("not run")
    with np.load(path) as saved:
        arrays = build_input(panel, config)
        if str(saved["digest"]) != str(arrays["digest"]):
            log_event(logger, "neural_rung_is_stale", file=path.name)
            return NeuralResult("stale")
        predicted = saved["predicted"]
        details = json.loads(str(saved["details"]))
    scored = np.concatenate([np.arange(first, first + n) for first, n in arrays["folds"]])
    return NeuralResult("scored", predicted[scored], details)
