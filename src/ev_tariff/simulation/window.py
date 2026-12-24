"""A run of consecutive days, priced one after the other with only what was known at the time."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Self

import numpy as np
import pandas as pd

from ev_tariff.config import PricingConfig
from ev_tariff.data.panel import CityPanel, FloatArray
from ev_tariff.forecasting.splits import day_range
from ev_tariff.optimization.guardrails import Decision
from ev_tariff.optimization.policies import DayContext, price_context
from ev_tariff.optimization.robust import DayForecast, past_errors
from ev_tariff.optimization.rules import HOURS_PER_DAY, Rules, Yesterday

Policy = Callable[[DayContext], Decision]


@dataclass(frozen=True)
class ForecastArchive:
    """Every out-of-sample forecast made so far. Arrays are days by hours by zones."""

    days: tuple[date, ...]
    blocks: tuple[str, ...]  # which model made the forecast for each day
    actual: FloatArray
    forecast: DayForecast

    @classmethod
    def load(cls, path: Path, zones: int) -> Self:
        frame = pd.read_parquet(path)

        def by_day(column: str) -> FloatArray:
            values = frame[column].to_numpy(dtype=np.float64)
            return values.reshape(-1, HOURS_PER_DAY, zones)

        first_rows = frame.iloc[:: HOURS_PER_DAY * zones]
        return cls(
            days=tuple(stamp.date() for stamp in first_rows["timestamp"]),
            blocks=tuple(first_rows["block"]),
            actual=by_day("actual_kwh"),
            forecast=DayForecast(
                by_day("forecast_kwh"),
                by_day("raw_low_kwh"),
                by_day("raw_high_kwh"),
                by_day("level_kwh"),
            ),
        )

    def model_start(self, day: date) -> date:
        """First day that the model used for `day` had to forecast."""
        return self.days[self.blocks.index(self.blocks[self.days.index(day)])]

    def errors_before(self, day: date, trim: float) -> FloatArray:
        """Errors made before `day`. With the first day of a model, all come from older models."""
        earlier = np.array([known < day for known in self.days])
        if not earlier.any():
            raise ValueError(f"No out-of-sample forecasts exist before {day}")
        return past_errors(self.actual[earlier], self.forecast.days(earlier), trim)


@dataclass(frozen=True)
class Window:
    contexts: tuple[DayContext, ...]
    actual: FloatArray  # hours by zones over the whole window
    posted: FloatArray

    @property
    def rules(self) -> Rules:
        return self.contexts[0].rules

    @property
    def start(self) -> Yesterday:
        return self.contexts[0].yesterday

    @property
    def limit(self) -> FloatArray:
        return np.concatenate([context.limit for context in self.contexts])


def build_window(
    panel: CityPanel,
    archive: ForecastArchive,
    days: tuple[date, date],
    pricing: PricingConfig,
    grid_share: float | None = None,
) -> Window:
    """Collect what was known on each day. The price rules are fixed on the first day."""
    contexts = []
    for day in day_range(*days):
        known = price_context(panel, day, days[0], pricing, grid_share)
        errors = archive.errors_before(archive.model_start(day), pricing.optimizer.error_trim)
        forecast = archive.forecast.days(archive.days.index(day))
        contexts.append(DayContext(**vars(known), forecast=forecast, errors=errors))
    truth = panel.between(*days)
    return Window(tuple(contexts), truth.energy, truth.posted)


def roll(window: Window, policy: Policy) -> list[Decision]:
    """Price the days in order. Each day starts from the policy's own previous tariff."""
    yesterday, decisions = window.start, []
    for context in window.contexts:
        decisions.append(policy(replace(context, yesterday=yesterday)))
        yesterday = Yesterday.of(decisions[-1].price)
    return decisions


def tariff(decisions: list[Decision]) -> FloatArray:
    return np.concatenate([decision.price for decision in decisions])
