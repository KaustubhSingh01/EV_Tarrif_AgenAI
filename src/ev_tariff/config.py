"""Typed configuration, loaded from YAML. Unknown keys and out-of-range values are rejected."""

import hashlib
import itertools
import json
import os
from datetime import date
from pathlib import Path
from typing import Annotated, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

RAW_DIR_ENV = "EV_TARIFF_RAW_DIR"
PRICING_FILE = "pricing_scenarios.yaml"  # next to the main config

Share = Annotated[float, Field(gt=0, lt=1)]
Band = tuple[float, float]
Days = tuple[date, date]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PathsConfig(StrictModel):
    raw_dir: Path
    processed_dir: Path
    artifacts_dir: Path
    logs_dir: Path


class DataConfig(StrictModel):
    dataset_name: str
    timezone: str
    raw_interval_minutes: Annotated[int, Field(gt=0, le=60)]
    first_day: date
    last_day: date
    expected_zones: Annotated[int, Field(gt=0)]
    expected_piles: Annotated[int, Field(gt=0)]
    expected_edges: Annotated[int, Field(ge=0)]
    slow_charger_kw: Annotated[float, Field(gt=0)]
    flatline_hours: Annotated[int, Field(ge=2)]

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.last_day < self.first_day:
            raise ValueError("data.last_day is before data.first_day")
        if 60 % self.raw_interval_minutes:
            raise ValueError("data.raw_interval_minutes must divide one hour")
        return self

    @property
    def expected_days(self) -> int:
        return (self.last_day - self.first_day).days + 1

    @property
    def expected_hours(self) -> int:
        return self.expected_days * 24


class ElasticityConfig(StrictModel):
    estimation_end: date
    log_offsets: tuple[Annotated[float, Field(gt=0)], ...]
    bootstrap_replicates: Annotated[int, Field(ge=20)]
    confidence: Share
    min_residual_sd: Annotated[float, Field(gt=0)]
    placebo_lead_hours: Annotated[int, Field(ge=24)]
    prior_own: Band
    prior_adjacent_cross: Band

    @model_validator(mode="after")
    def _check(self) -> Self:
        low, high = self.prior_own
        if not low < high < 0:
            raise ValueError("elasticity.prior_own must be an increasing pair of negative numbers")
        low, high = self.prior_adjacent_cross
        if not 0 <= low < high:
            raise ValueError("elasticity.prior_adjacent_cross must be increasing and non-negative")
        return self


class BoosterConfig(StrictModel):
    rounds: Annotated[int, Field(gt=0)]
    learning_rate: Share
    num_leaves: Annotated[int, Field(gt=1)]
    min_data_in_leaf: Annotated[int, Field(gt=0)]
    feature_fraction: Annotated[float, Field(gt=0, le=1)]
    bagging_fraction: Annotated[float, Field(gt=0, le=1)]
    lambda_l2: Annotated[float, Field(ge=0)]
    zone_smoothing: Annotated[float, Field(ge=0)]


class ForecastConfig(StrictModel):
    train_start: date
    folds: tuple[Days, ...]
    holdout: Days
    unseen_zone_share: Share
    interval_coverage: Share
    booster: BoosterConfig

    @model_validator(mode="after")
    def _check(self) -> Self:
        if len(self.folds) < 2:
            raise ValueError("forecast.folds needs at least two folds")
        blocks = [*self.folds, self.holdout]
        if any(last < first for first, last in blocks):
            raise ValueError("a forecast block ends before it starts")
        if blocks[0][0] <= self.train_start:
            raise ValueError("forecast.train_start leaves no training days before the first fold")
        for (_, before), (after, _) in itertools.pairwise(blocks):
            if after <= before:
                raise ValueError("forecast folds and holdout must follow each other in time")
        return self


class RulesConfig(StrictModel):
    """How price limits are read from past prices."""

    own_price_quantiles: Band
    dynamic_ratio_quantiles: Band
    dynamic_ramp_quantile: Share
    own_ramp_quantile: Share
    cap_window_days: Annotated[int, Field(gt=0)]
    max_day_shift: Share


Hours = tuple[Annotated[int, Field(ge=0, le=23)], ...]
Positive = Annotated[float, Field(gt=0)]
NonNegative = Annotated[float, Field(ge=0)]


class EnergyCost(StrictModel):
    valley: Positive
    shoulder: Positive
    peak: Positive


class CostsConfig(StrictModel):
    valley_hours: Hours
    peak_hours: Hours
    energy_per_kwh: dict[str, EnergyCost]
    peak_charge_per_kw_day: NonNegative
    overload_per_kwh: NonNegative

    @model_validator(mode="after")
    def _check(self) -> Self:
        if set(self.valley_hours) & set(self.peak_hours):
            raise ValueError("costs: an hour cannot be both valley and peak")
        if "base" not in self.energy_per_kwh:
            raise ValueError("costs.energy_per_kwh needs a 'base' scenario")
        return self

    def hourly(self, scenario: str) -> list[float]:
        levels = self.energy_per_kwh[scenario]
        return [
            levels.valley
            if hour in self.valley_hours
            else levels.peak
            if hour in self.peak_hours
            else levels.shoulder
            for hour in range(24)
        ]


class LimitsConfig(StrictModel):
    grid_share_of_peak: Positive
    pile_power_quantile: Share
    feeders: Annotated[int, Field(gt=0)]


class OptimizerConfig(StrictModel):
    solver: Literal["CLARABEL", "OSQP"]
    time_limit_seconds: Positive
    scenario_count: Annotated[int, Field(ge=20, le=50)]
    error_trim: Annotated[float, Field(ge=0, lt=0.1)]
    cvar_level: Share
    risk_weight: NonNegative
    smoothness: NonNegative
    fairness: Literal["average", "average and bill"]


class SimulationConfig(StrictModel):
    tuning_days: Days
    tuning_worlds: Annotated[int, Field(gt=0)]
    worlds: Annotated[int, Field(gt=0)]
    noise: NonNegative
    stress_own_elasticity: tuple[Annotated[float, Field(le=0)], ...]
    risk_grid: tuple[NonNegative, ...]
    smoothness_grid: tuple[NonNegative, ...]
    peak_multipliers: tuple[NonNegative, ...]
    grid_shares: tuple[Positive, ...]


class PricingConfig(StrictModel):
    """Contents of pricing_scenarios.yaml."""

    costs: CostsConfig
    limits: LimitsConfig
    rules: RulesConfig
    optimizer: OptimizerConfig
    simulation: SimulationConfig


class AlertLimits(StrictModel):
    """Ranges outside of which the daily job raises an alert."""

    error_vs_baseline: Positive
    error_vs_backtest: Positive
    coverage: Band
    input_psi: Positive
    fallback_rate: Annotated[float, Field(ge=0, lt=1)]
    solve_seconds_p95: Positive
    overload_share: Share


class OperationsConfig(StrictModel):
    job_history: Annotated[int, Field(gt=0)]
    recent_days: Annotated[int, Field(gt=0)]
    alerts: AlertLimits


class Config(StrictModel):
    edition: Literal["remastered"]
    seed: Annotated[int, Field(ge=0)]
    paths: PathsConfig
    data: DataConfig
    elasticity: ElasticityConfig
    forecast: ForecastConfig
    pricing: PricingConfig
    operations: OperationsConfig

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.forecast.holdout[1] > self.data.last_day:
            raise ValueError("forecast.holdout runs past the data")
        if (self.forecast.train_start - self.data.first_day).days < 7:
            raise ValueError("forecast.train_start needs seven earlier days of lag history")
        if self.elasticity.estimation_end >= self.forecast.holdout[0]:
            raise ValueError("elasticity.estimation_end reaches into the holdout")
        if self.pricing.simulation.tuning_days[1] >= self.forecast.holdout[0]:
            raise ValueError("pricing.simulation.tuning_days reach into the holdout")
        return self

    def digest(self) -> str:
        """Hash of every setting that can change a result. Paths and alert limits cannot."""
        payload = self.model_dump(mode="json", exclude={"paths", "operations"})
        text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _read_mapping(path: Path) -> dict[str, object]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path} does not contain a mapping")
    return raw


def load_config(path: str | Path = "configs/base.yaml") -> Config:
    """Read and validate a config with its pricing file, and make its paths absolute."""
    root = repo_root()
    config_path = Path(path) if Path(path).is_absolute() else root / path
    pricing = _read_mapping(config_path.with_name(PRICING_FILE))
    config = Config.model_validate(_read_mapping(config_path) | {"pricing": pricing})
    folders = {name: root / value for name, value in config.paths}
    if override := os.environ.get(RAW_DIR_ENV):
        folders["raw_dir"] = Path(override)
    return config.model_copy(update={"paths": PathsConfig(**folders)})
