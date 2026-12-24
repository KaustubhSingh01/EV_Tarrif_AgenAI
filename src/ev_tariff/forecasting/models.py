"""LightGBM quantile models of demand, trained relative to each zone's recent level.

Weighting each row by that level makes the training loss equal to the pinball loss in kWh. For the
median this is the absolute error, so the model minimizes the numerator of WAPE directly.
"""

from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Self

import lightgbm as lgb
import numpy as np

from ev_tariff.artifacts import read_json, write_json
from ev_tariff.config import BoosterConfig
from ev_tariff.data.panel import FloatArray
from ev_tariff.features.build import ZONE_COLUMN, DayTable
from ev_tariff.forecasting.conformal import Calibration

THREADS_PER_MODEL = 2
FORECASTER_FILE = "forecaster.json"


@dataclass(frozen=True)
class QuantileModel:
    booster: lgb.Booster
    base: str | None  # the baseline whose residual is modelled, or None to model demand directly

    def predict(self, table: DayTable) -> FloatArray:
        columns = [table.names.index(name) for name in self.booster.feature_name()]
        relative = self.booster.predict(table.values[:, columns], num_threads=THREADS_PER_MODEL)
        start = table.baselines[self.base] if self.base else 0.0
        return np.maximum(start + table.level * np.asarray(relative, dtype=np.float64), 0.0)


def fit_quantile(
    table: DayTable,
    actual: FloatArray,
    quantile: float,
    base: str | None,
    config: BoosterConfig,
    seed: int,
    without: tuple[str, ...] = (),
) -> QuantileModel:
    if actual.shape != table.level.shape:
        raise ValueError("One actual value is needed for every row of the table")
    names = [name for name in table.names if name not in without]
    columns = [table.names.index(name) for name in names]
    start = table.baselines[base] if base else 0.0
    data = lgb.Dataset(
        table.values[:, columns],
        label=(actual - start) / table.level,
        weight=table.level / table.level.mean(),
        feature_name=names,
        categorical_feature=[ZONE_COLUMN] if ZONE_COLUMN in names else [],
    )
    parameters = {
        "objective": "quantile",
        "alpha": quantile,
        "learning_rate": config.learning_rate,
        "num_leaves": config.num_leaves,
        "min_data_in_leaf": config.min_data_in_leaf,
        "feature_fraction": config.feature_fraction,
        "bagging_fraction": config.bagging_fraction,
        "bagging_freq": 1,
        "lambda_l2": config.lambda_l2,
        "cat_smooth": config.zone_smoothing,
        "cat_l2": config.zone_smoothing,
        "seed": seed,
        "deterministic": True,
        "force_row_wise": True,
        "num_threads": THREADS_PER_MODEL,
        "verbosity": -1,
    }
    return QuantileModel(lgb.train(parameters, data, num_boost_round=config.rounds), base)


@dataclass(frozen=True)
class Forecast:
    """Demand in kWh per hour, one value per row of the table it was made from."""

    point: FloatArray
    raw_low: FloatArray
    raw_high: FloatArray
    level: FloatArray
    low: FloatArray | None = None  # calibrated bounds
    high: FloatArray | None = None

    def calibrated(self, calibration: Calibration) -> "Forecast":
        low, high = calibration.apply(self.raw_low, self.raw_high, self.level)
        return replace(self, low=np.minimum(low, self.point), high=np.maximum(high, self.point))


@dataclass(frozen=True)
class Forecaster:
    """The deployed forecast: a median model, two interval models and their calibration."""

    median: QuantileModel
    low: QuantileModel
    high: QuantileModel
    trained_through: date
    calibration: Calibration | None = None

    def predict(self, table: DayTable) -> Forecast:
        if min(table.days) <= self.trained_through:
            raise ValueError(f"The model has already seen {min(table.days)}")
        point = self.median.predict(table)
        forecast = Forecast(
            point=point,
            raw_low=np.minimum(self.low.predict(table), point),
            raw_high=np.maximum(self.high.predict(table), point),
            level=table.level,
        )
        return forecast.calibrated(self.calibration) if self.calibration else forecast

    def save(self, folder: Path) -> list[Path]:
        if self.calibration is None:
            raise ValueError("Calibrate the intervals before saving the forecaster")
        folder.mkdir(parents=True, exist_ok=True)
        paths = []
        for name in ("median", "low", "high"):
            path = folder / f"{name}.txt"
            text = getattr(self, name).booster.model_to_string()
            path.write_text(text, encoding="utf-8", newline="\n")
            paths.append(path)
        details = {
            "trained_through": self.trained_through,
            "base": self.median.base,
            "calibration_edges": self.calibration.edges,
            "calibration_corrections": self.calibration.corrections,
        }
        write_json(folder / FORECASTER_FILE, details)
        return [*paths, folder / FORECASTER_FILE]

    @classmethod
    def load(cls, folder: Path) -> Self:
        details = read_json(folder / FORECASTER_FILE)

        def model(name: str) -> QuantileModel:
            text = (folder / f"{name}.txt").read_text(encoding="utf-8")
            return QuantileModel(lgb.Booster(model_str=text), details["base"])

        return cls(
            median=model("median"),
            low=model("low"),
            high=model("high"),
            trained_through=date.fromisoformat(details["trained_through"]),
            calibration=Calibration(
                np.array(details["calibration_edges"]), np.array(details["calibration_corrections"])
            ),
        )
