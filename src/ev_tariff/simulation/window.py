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
from ev_tariff.optimization.limits import charger_limit, local_limit, whole_day
from ev_tariff.optimization.policies import DayContext, usual_price_shape
from ev_tariff.optimization.robust import DayForecast, past_errors
from ev_tariff.optimization.rules import HOURS_PER_DAY, Rules, Yesterday, build_rules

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

    def errors_before(self, day: date, trim: float) -> FloatArray:
        """Errors of the models that were replaced before `day`, so all are out of sample."""
        block = self.blocks[self.days.index(day)]
        earlier = np.array([known < day for known in self.days]) & (np.array(self.blocks) != block)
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
    share = pricing.limits.grid_share_of_peak if grid_share is None else grid_share
    takeover = panel.before(days[0])
    rules = build_rules(takeover, pricing.rules)
    shape = usual_price_shape(takeover)
    contexts = []
    for day in day_range(*days):
        history = panel.before(day)
        charger = charger_limit(history, pricing.limits.pile_power_quantile)
        contexts.append(
            DayContext(
                day=day,
                forecast=archive.forecast.days(archive.days.index(day)),
                errors=archive.errors_before(day, pricing.optimizer.error_trim),
                reference=history.posted[-HOURS_PER_DAY:],
                limit=whole_day(local_limit(history, charger, share)),
                charger_limit=charger,
                rules=rules,
                yesterday=Yesterday.of(history.posted),
                usual_shape=shape,
            )
        )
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
