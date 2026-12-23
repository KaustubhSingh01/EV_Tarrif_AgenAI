"""Typed configuration, loaded from YAML. Unknown keys and out-of-range values are rejected."""

import hashlib
import json
import os
from datetime import date
from pathlib import Path
from typing import Annotated, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

RAW_DIR_ENV = "EV_TARIFF_RAW_DIR"

Share = Annotated[float, Field(gt=0, lt=1)]
Band = tuple[float, float]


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


class Config(StrictModel):
    edition: Literal["remastered"]
    seed: Annotated[int, Field(ge=0)]
    paths: PathsConfig
    data: DataConfig
    elasticity: ElasticityConfig

    def digest(self) -> str:
        """Hash of every setting that can change a result. Paths are left out on purpose."""
        payload = self.model_dump(mode="json", exclude={"paths"})
        text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_config(path: str | Path = "configs/base.yaml") -> Config:
    """Read and validate a YAML config, and make its paths absolute."""
    root = repo_root()
    config_path = Path(path) if Path(path).is_absolute() else root / path
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{config_path} does not contain a mapping")
    config = Config.model_validate(raw)
    folders = {name: root / value for name, value in config.paths}
    if override := os.environ.get(RAW_DIR_ENV):
        folders["raw_dir"] = Path(override)
    return config.model_copy(update={"paths": PathsConfig(**folders)})
