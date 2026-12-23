"""Model inputs for a target day, built only from data at least 24 hours older than each hour.

The tariff for day D is published at 00:00, so `day_table` first cuts the panel off at that moment.
On top of that, the inputs for hour h stop at hour h of day D-1. Training, backtests and the daily
job all use this one function, so they cannot drift apart.

Demand inputs are divided by the zone's own recent level, so small and large zones share one model
and a zone that suddenly grows tenfold still looks familiar.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np

from ev_tariff.data.panel import BoolArray, CityPanel, FloatArray, IntArray

HOURS_PER_DAY = 24
MIN_HISTORY_DAYS = 7
WINDOWS = (24, 72, 168)
DAY_WEIGHTS = 0.6 ** np.arange(7)  # yesterday counts most in the recency-weighted mean
MIN_LEVEL_KWH = 1.0
ZONE_COLUMN = "zone_code"
RECENT_MEAN = "recency-weighted same-hour mean"


@dataclass(frozen=True)
class DayTable:
    """One row per day, hour and zone, in that order."""

    days: tuple[date, ...]
    names: tuple[str, ...]
    values: FloatArray
    level: FloatArray  # the zone's recent mean demand, kWh per hour
    baselines: dict[str, FloatArray]  # simple forecasts in kWh
    zone: IntArray
    hour: IntArray

    def column(self, name: str) -> FloatArray:
        return self.values[:, self.names.index(name)]

    def select(self, rows: BoolArray) -> "DayTable":
        return DayTable(
            days=self.days,
            names=self.names,
            values=self.values[rows],
            level=self.level[rows],
            baselines={name: values[rows] for name, values in self.baselines.items()},
            zone=self.zone[rows],
            hour=self.hour[rows],
        )


def _ratio(top: FloatArray, bottom: FloatArray, otherwise: FloatArray | float) -> FloatArray:
    """top / bottom, or `otherwise` where the bottom is zero."""
    fallback = np.array(np.broadcast_to(otherwise, bottom.shape), dtype=np.float64)
    return np.divide(top, bottom, out=fallback, where=bottom > 0)


def _rolling(history: FloatArray, ends: IntArray, window: int) -> tuple[FloatArray, ...]:
    """Mean, standard deviation and maximum over the `window` hours up to and including each end.

    On the first training day the 168-hour window is cut short by the start of the data.
    """
    parts = [history[max(0, end + 1 - window) : end + 1] for end in ends]
    return (
        np.array([part.mean(axis=0) for part in parts]),
        np.array([part.std(axis=0) for part in parts]),
        np.array([part.max(axis=0) for part in parts]),
    )


def _one_day(
    panel: CityPanel, day: date
) -> tuple[dict[str, FloatArray], FloatArray, dict[str, FloatArray]]:
    """Inputs, level and baselines for one day. Every array is 24 hours by zones."""
    known = panel.before(day)
    if known.n_hours < MIN_HISTORY_DAYS * HOURS_PER_DAY:
        raise ValueError(f"{day} needs {MIN_HISTORY_DAYS} days of history, has {known.n_hours} h")
    ends = known.n_hours - HOURS_PER_DAY + np.arange(HOURS_PER_DAY)  # hour h of the day before
    zones = known.zones
    piles = zones["pile_count"].to_numpy(dtype=np.float64)
    shape = (HOURS_PER_DAY, known.n_zones)

    def past_days(series: FloatArray) -> FloatArray:
        """The same hour on each of the last seven days, yesterday first."""
        return np.stack([series[ends - HOURS_PER_DAY * back] for back in range(7)])

    demand = past_days(known.energy)
    posted = past_days(known.posted)
    week_mean = demand.mean(axis=0)
    recent_mean = np.average(demand, axis=0, weights=DAY_WEIGHTS)
    weekday = day.weekday()
    same_type = ((weekday - np.arange(1, 8)) % 7 >= 5) == (weekday >= 5)

    rolling = {window: _rolling(known.energy, ends, window) for window in WINDOWS}
    day_level, week_level = rolling[24][0], rolling[168][0]
    level = np.maximum((day_level + rolling[72][0]) / 2, MIN_LEVEL_KWH)
    before_that = np.array([known.energy[max(0, end - 47) : end - 23].mean(axis=0) for end in ends])
    power_day = _ratio(day_level, _rolling(known.pile_hours, ends, 24)[0], 0.0)
    power_week = _ratio(week_level, _rolling(known.pile_hours, ends, 168)[0], 0.0)

    # How yesterday compared with a normal day, in neighbouring zones and in the whole city.
    links = known.adjacency.astype(np.float64)
    city = demand[0].sum(axis=1, keepdims=True) / week_mean.sum(axis=1, keepdims=True)
    hours = np.arange(HOURS_PER_DAY, dtype=np.float64)

    in_kwh = {
        "lag_24": demand[0],
        "lag_48": demand[1],
        "lag_72": demand[2],
        "lag_168": demand[6],
        "same_hour_mean_7d": week_mean,
        "same_hour_std_7d": demand.std(axis=0),
        "same_hour_recent": recent_mean,
        "same_hour_same_day_type": demand[same_type].mean(axis=0),
        "week_shape_at_recent_level": _ratio(week_mean * rolling[72][0], week_level, 0.0),
    }
    for window, (mean, spread, highest) in rolling.items():
        in_kwh[f"roll_mean_{window}"] = mean
        in_kwh[f"roll_std_{window}"] = spread
        in_kwh[f"roll_max_{window}"] = highest
    other = {
        "log_week_level": np.log(np.maximum(week_level, MIN_LEVEL_KWH)),
        "day_vs_day_before": np.clip(_ratio(day_level, before_that, 1.0), 0.05, 20.0),
        "neighbour_lag_24_vs_week": _ratio(demand[0] @ links, week_mean @ links, city),
        "city_lag_24_vs_week": city,
        "kwh_per_pile_hour_24": power_day,
        "power_vs_week": np.clip(_ratio(power_day, power_week, 1.0), 0.05, 20.0),
        "utilization_lag_24": known.utilization[ends],
        "duration_lag_24": known.pile_hours[ends] / piles,
        "posted_lag_24": posted[0],
        "posted_lag_168": posted[6],
        "posted_vs_week": posted[0] / posted.mean(axis=0),
        "hour": hours[:, None],
        "hour_sin": np.sin(2 * np.pi * hours / 24)[:, None],
        "hour_cos": np.cos(2 * np.pi * hours / 24)[:, None],
        "dow_sin": np.sin(2 * np.pi * weekday / 7),
        "dow_cos": np.cos(2 * np.pi * weekday / 7),
        "is_weekend": float(weekday >= 5),
        "is_cbd": zones["is_cbd"].to_numpy(dtype=np.float64),
        "is_dynamic": zones["is_dynamic"].to_numpy(dtype=np.float64),
        "pile_count": piles,
        "fast_share": zones["fast_count"].to_numpy(dtype=np.float64) / piles,
        ZONE_COLUMN: np.arange(known.n_zones, dtype=np.float64),
    }
    columns = {name: values / level for name, values in in_kwh.items()}
    columns |= {name: np.broadcast_to(values, shape) for name, values in other.items()}
    zone_mean = np.cumsum(known.energy, axis=0)[ends] / (ends + 1)[:, None]
    baselines = {
        "zone mean": zone_mean,
        "lag 24 h": demand[0],
        "lag 168 h": demand[6],
        "weekday-aware persistence": demand[0] if same_type[0] else demand[6],
        "mean of lags 24 and 168": (demand[0] + demand[6]) / 2,
        "7-day same-hour mean": week_mean,
        RECENT_MEAN: recent_mean,
    }
    return columns, level, baselines


def day_table(panel: CityPanel, days: Sequence[date]) -> DayTable:
    """Inputs for every zone and hour of the given days."""
    blocks = [_one_day(panel, day) for day in days]
    names = tuple(blocks[0][0])
    hour, zone = (axis.ravel() for axis in np.indices((HOURS_PER_DAY, panel.n_zones)))
    return DayTable(
        days=tuple(days),
        names=names,
        values=np.concatenate(
            [np.column_stack([columns[name].ravel() for name in names]) for columns, _, _ in blocks]
        ),
        level=np.concatenate([level.ravel() for _, level, _ in blocks]),
        baselines={
            name: np.concatenate([baselines[name].ravel() for _, _, baselines in blocks])
            for name in blocks[0][2]
        },
        zone=np.tile(zone, len(blocks)),
        hour=np.tile(hour, len(blocks)),
    )


def actual_demand(panel: CityPanel, days: Sequence[date]) -> FloatArray:
    """What was really charged on the given days, in the row order of `day_table`."""
    return np.concatenate([panel.energy[panel.rows(day, day)].ravel() for day in days])
