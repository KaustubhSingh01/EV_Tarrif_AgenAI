"""The hourly panel as aligned matrices: one row per hour, one column per zone.

`price` is what customers paid per kWh (weighted by volume), so it is used for billing. `posted` is
the plain hourly average of the posted tariff, so it does not depend on demand. Elasticity, features
and tariff limits use `posted`.
"""

from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Self

import numpy as np
import numpy.typing as npt
import pandas as pd

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

PANEL_FILE = "zone_hour_panel.parquet"
ZONES_FILE = "zones_metadata.parquet"
EDGES_FILE = "zone_adjacency.parquet"


@dataclass(frozen=True)
class CityPanel:
    timestamps: pd.DatetimeIndex
    zone_ids: IntArray
    energy: FloatArray
    price: FloatArray
    posted: FloatArray
    pile_hours: FloatArray
    utilization: FloatArray
    zones: pd.DataFrame
    adjacency: BoolArray

    @classmethod
    def from_frames(cls, panel: pd.DataFrame, zones: pd.DataFrame, edges: pd.DataFrame) -> Self:
        zone_ids = zones["zone_id"].to_numpy(dtype=np.int64)
        n_zones = zone_ids.size
        panel = panel.sort_values(["zone_id", "timestamp"], kind="stable")
        if len(panel) % n_zones:
            raise ValueError("The panel is not balanced: some zones have more hours than others")
        n_hours = len(panel) // n_zones
        ids = panel["zone_id"].to_numpy().reshape(n_zones, n_hours)
        if not np.array_equal(ids, np.repeat(np.sort(zone_ids)[:, None], n_hours, axis=1)):
            raise ValueError("Panel zones and zone metadata do not match")
        stamps = panel["timestamp"].to_numpy().reshape(n_zones, n_hours)
        timestamps = pd.DatetimeIndex(stamps[0])
        if not (stamps == stamps[0]).all() or n_hours % 24 or timestamps[0].hour != 0:
            raise ValueError("Every zone must cover the same whole days")
        order = np.argsort(np.argsort(zone_ids))

        def matrix(column: str) -> FloatArray:
            values = panel[column].to_numpy(dtype=np.float64).reshape(n_zones, n_hours)
            return values[order].T.copy()

        position = {int(zone): index for index, zone in enumerate(zone_ids)}
        adjacency = np.zeros((n_zones, n_zones), dtype=bool)
        rows = edges["zone_id"].map(position).to_numpy(dtype=np.int64)
        cols = edges["neighbor_id"].map(position).to_numpy(dtype=np.int64)
        adjacency[rows, cols] = True
        return cls(
            timestamps=timestamps,
            zone_ids=zone_ids,
            energy=matrix("energy_kwh"),
            price=matrix("price"),
            posted=matrix("price_simple"),
            pile_hours=matrix("pile_hours"),
            utilization=matrix("utilization"),
            zones=zones.reset_index(drop=True),
            adjacency=adjacency,
        )

    @classmethod
    def load(cls, processed_dir: Path) -> Self:
        return cls.from_frames(
            pd.read_parquet(processed_dir / PANEL_FILE),
            pd.read_parquet(processed_dir / ZONES_FILE),
            pd.read_parquet(processed_dir / EDGES_FILE),
        )

    @property
    def n_hours(self) -> int:
        return len(self.timestamps)

    @property
    def n_zones(self) -> int:
        return int(self.zone_ids.size)

    @property
    def hour(self) -> IntArray:
        return self.timestamps.hour.to_numpy(dtype=np.int64)

    @property
    def weekday(self) -> IntArray:
        """Monday is 0."""
        return self.timestamps.day_of_week.to_numpy(dtype=np.int64)

    @property
    def days(self) -> list[date]:
        return [stamp.date() for stamp in self.timestamps[::24]]

    def rows(self, first: date, last: date) -> slice:
        """Row range covering whole days from first to last, both included."""
        days = self.days
        if first not in days or last not in days or last < first:
            raise ValueError(f"{first} to {last} is not inside the panel ({days[0]} to {days[-1]})")
        return slice(days.index(first) * 24, (days.index(last) + 1) * 24)

    def _take(self, rows: slice, zones: BoolArray | None = None) -> Self:
        keep = np.ones(self.n_zones, dtype=bool) if zones is None else zones
        return replace(
            self,
            timestamps=self.timestamps[rows],
            zone_ids=self.zone_ids[keep],
            energy=self.energy[rows][:, keep],
            price=self.price[rows][:, keep],
            posted=self.posted[rows][:, keep],
            pile_hours=self.pile_hours[rows][:, keep],
            utilization=self.utilization[rows][:, keep],
            zones=self.zones.loc[keep].reset_index(drop=True),
            adjacency=self.adjacency[np.ix_(keep, keep)],
        )

    def before(self, day: date) -> Self:
        """Only what is known when the tariff for `day` is published at 00:00."""
        count = int(np.searchsorted(self.timestamps.to_numpy(), np.datetime64(day)))
        return self._take(slice(0, count))

    def between(self, first: date, last: date) -> Self:
        return self._take(self.rows(first, last))

    def subset(self, zones: BoolArray) -> Self:
        return self._take(slice(None), zones)
