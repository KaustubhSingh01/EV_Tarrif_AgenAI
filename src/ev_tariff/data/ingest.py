"""Raw ST-EVCDP files to one hourly table per zone.

Every rule here is backed by a check: a file that does not match its expected layout raises
`DataContractError` instead of being repaired quietly.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ev_tariff.artifacts import sha256_file
from ev_tariff.config import DataConfig
from ev_tariff.data.panel import EDGES_FILE, PANEL_FILE, ZONES_FILE, BoolArray, FloatArray, IntArray

SERIES_FILES = {
    "volume_kwh": "volume.csv",
    "duration_h": "duration.csv",
    "occupancy": "occupancy.csv",
    "price": "price.csv",
}
RAW_FILES = (*SERIES_FILES.values(), "time.csv", "information.csv", "adj.csv", "distance.csv")
PRICE_TOLERANCE = 1e-6


class DataContractError(ValueError):
    """The data does not have the shape or units the rest of the package relies on."""


@dataclass(frozen=True)
class RawCity:
    timestamps: pd.DatetimeIndex
    zone_ids: IntArray
    volume_kwh: FloatArray
    duration_h: FloatArray
    occupancy: FloatArray
    price: FloatArray
    zones: pd.DataFrame
    adjacency: BoolArray
    distance_km: FloatArray
    sha256: dict[str, str]


def _read_csv(path: Path) -> pd.DataFrame:
    # utf-8-sig also reads files without a byte-order mark. Only time.csv has one.
    return pd.read_csv(path, encoding="utf-8-sig")


def _read_timestamps(path: Path, step_minutes: int) -> pd.DatetimeIndex:
    parts = _read_csv(path)[["year", "month", "day", "hour", "minute", "second"]]
    stamps = pd.DatetimeIndex(pd.to_datetime(parts))
    steps = np.unique(np.diff(stamps.to_numpy()))
    if steps.size != 1 or steps[0] != np.timedelta64(step_minutes, "m"):
        raise DataContractError(f"{path.name} is not evenly spaced at {step_minutes} minutes")
    return stamps


def _read_series(path: Path, n_rows: int) -> tuple[IntArray, FloatArray]:
    frame = _read_csv(path)
    counter = frame.pop("timestamp").to_numpy()
    if not np.array_equal(counter, np.arange(1, n_rows + 1)):
        raise DataContractError(f"{path.name} does not have one row per timestamp, in order")
    values = frame.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise DataContractError(f"{path.name} has missing or infinite values")
    return frame.columns.to_numpy(dtype=np.int64), values


def _read_square(path: Path, zone_ids: IntArray) -> FloatArray:
    frame = _read_csv(path)
    columns = frame.columns[1:].to_numpy(dtype=np.int64)
    values = frame.iloc[:, 1:].to_numpy(dtype=np.float64)
    if not np.array_equal(columns, zone_ids) or values.shape != (zone_ids.size, zone_ids.size):
        raise DataContractError(f"{path.name} does not list the same zones as the time series")
    if not np.array_equal(values, values.T):
        raise DataContractError(f"{path.name} is not symmetric")
    return values


def load_raw(raw_dir: Path, config: DataConfig) -> RawCity:
    missing = [name for name in RAW_FILES if not (raw_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing raw files in {raw_dir}: {', '.join(missing)}")
    stamps = _read_timestamps(raw_dir / "time.csv", config.raw_interval_minutes)
    series: dict[str, FloatArray] = {}
    zone_ids: IntArray | None = None
    for name, file in SERIES_FILES.items():
        ids, series[name] = _read_series(raw_dir / file, len(stamps))
        if zone_ids is None:
            zone_ids = ids
        elif not np.array_equal(ids, zone_ids):
            raise DataContractError(f"{file} lists its zones in a different order")
    assert zone_ids is not None
    info = _read_csv(raw_dir / "information.csv")
    if sorted(info["grid"]) != sorted(zone_ids.tolist()):
        raise DataContractError("information.csv does not cover the same zones as the time series")
    zones = info.set_index("grid").loc[zone_ids].reset_index()
    if not (zones["count"] == zones["fast_count"] + zones["slow_count"]).all():
        raise DataContractError("information.csv: fast and slow piles do not add up to the count")
    if (zones["count"] <= 0).any():
        raise DataContractError("information.csv lists a zone without charging piles")
    adjacency = _read_square(raw_dir / "adj.csv", zone_ids).astype(bool)
    np.fill_diagonal(adjacency, False)
    return RawCity(
        timestamps=stamps,
        zone_ids=zone_ids,
        zones=zones,
        adjacency=adjacency,
        distance_km=_read_square(raw_dir / "distance.csv", zone_ids),
        sha256={name: sha256_file(raw_dir / name) for name in RAW_FILES},
        **series,
    )


def _by_hour(values: FloatArray, per_hour: int) -> FloatArray:
    """Reshape (intervals, zones) to (hours, intervals per hour, zones)."""
    if len(values) % per_hour:
        raise DataContractError("The raw files do not cover whole hours")
    return values.reshape(-1, per_hour, values.shape[1])


def build_hourly_panel(raw: RawCity, config: DataConfig) -> pd.DataFrame:
    """Energy and charging time are summed, occupancy is averaged, price is volume weighted."""
    per_hour = 60 // config.raw_interval_minutes
    volume = _by_hour(raw.volume_kwh, per_hour)
    duration = _by_hour(raw.duration_h, per_hour)
    occupancy = _by_hour(raw.occupancy, per_hour)
    price = _by_hour(raw.price, per_hour)
    piles = raw.zones["count"].to_numpy(dtype=np.float64)

    energy = volume.sum(axis=1)
    pile_hours = duration.sum(axis=1)
    price_simple = price.mean(axis=1)
    price_weighted = np.divide(
        (price * volume).sum(axis=1), energy, out=price_simple.copy(), where=energy > 0
    )
    over_readings = (occupancy > piles).sum(axis=1)
    city = raw.volume_kwh.sum(axis=1)
    first_hour_partial = bool(city[0] < 0.8 * city[1:per_hour].mean())

    n_hours, n_zones = energy.shape
    hours = raw.timestamps[::per_hour]

    def column(values: FloatArray | IntArray | BoolArray) -> np.ndarray:
        return values.T.reshape(-1)

    partial = np.zeros((n_hours, n_zones), dtype=bool)
    partial[0] = first_hour_partial
    return pd.DataFrame(
        {
            "zone_id": np.repeat(raw.zone_ids, n_hours),
            "timestamp": np.tile(hours.to_numpy(), n_zones),
            "energy_kwh": column(energy),
            "pile_hours": column(pile_hours),
            "occupancy_mean": column(occupancy.mean(axis=1)),
            "occupancy_max": column(occupancy.max(axis=1)),
            "pile_count": np.repeat(piles.astype(np.int64), n_hours),
            "utilization": column(occupancy.mean(axis=1) / piles),
            "price": column(price_weighted),
            "price_simple": column(price_simple),
            "price_moved": column(np.ptp(price, axis=1) > PRICE_TOLERANCE),
            "over_capacity_readings": column(over_readings.astype(np.int64)),
            "is_over_capacity": column((over_readings > 0) | (pile_hours > piles + 1e-9)),
            "is_partial_hour": column(partial),
        }
    )


def longest_run(values: FloatArray) -> IntArray:
    """Longest stretch of identical consecutive values in each column."""
    best = np.ones(values.shape[1], dtype=np.int64)
    current = best.copy()
    for same in values[1:] == values[:-1]:
        current = np.where(same, current + 1, 1)
        best = np.maximum(best, current)
    return best


def build_zone_metadata(raw: RawCity, panel: pd.DataFrame, config: DataConfig) -> pd.DataFrame:
    n_zones = raw.zone_ids.size
    energy = panel["energy_kwh"].to_numpy().reshape(n_zones, -1).T
    pile_hours = panel["pile_hours"].to_numpy().reshape(n_zones, -1).T
    price = panel["price_simple"].to_numpy().reshape(n_zones, -1).T
    rate = np.divide(energy, pile_hours, out=np.full_like(energy, np.nan), where=pile_hours > 0)
    by_day = price.reshape(-1, 24, n_zones)
    slow_only = raw.zones["fast_count"].to_numpy() == 0
    rate_median = np.nanmedian(rate, axis=0)
    return pd.DataFrame(
        {
            "zone_id": raw.zone_ids,
            "pile_count": raw.zones["count"].to_numpy(dtype=np.int64),
            "fast_count": raw.zones["fast_count"].to_numpy(dtype=np.int64),
            "slow_count": raw.zones["slow_count"].to_numpy(dtype=np.int64),
            "area_km2": raw.zones["area"].to_numpy(dtype=np.float64),
            "longitude": raw.zones["lon"].to_numpy(dtype=np.float64),
            "latitude": raw.zones["la"].to_numpy(dtype=np.float64),
            "is_cbd": raw.zones["CBD"].to_numpy(dtype=np.int64) == 1,
            "is_dynamic": raw.zones["dynamic_pricing"].to_numpy(dtype=np.int64) == 1,
            "price_varies": np.ptp(price, axis=0) > PRICE_TOLERANCE,
            "median_daily_price_swing": np.median(np.ptp(by_day, axis=1), axis=0),
            "neighbors": raw.adjacency.sum(axis=1).astype(np.int64),
            "mean_kwh_per_hour": energy.mean(axis=0),
            "kwh_per_pile_hour_median": rate_median,
            "kwh_per_pile_hour_p99": np.nanquantile(rate, 0.99, axis=0),
            "zero_hour_share": (energy == 0).mean(axis=0),
            "longest_flat_hours": longest_run(energy),
            "power_mismatch": slow_only & (rate_median > 1.5 * config.slow_charger_kw),
        }
    )


def build_edges(raw: RawCity) -> pd.DataFrame:
    rows, cols = np.nonzero(raw.adjacency)
    return pd.DataFrame(
        {
            "zone_id": raw.zone_ids[rows],
            "neighbor_id": raw.zone_ids[cols],
            "distance_km": raw.distance_km[rows, cols],
        }
    )


def save_processed(
    processed_dir: Path, panel: pd.DataFrame, zones: pd.DataFrame, edges: pd.DataFrame
) -> dict[str, str]:
    """Write the three tables and return their checksums."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    checksums = {}
    for name, frame in {PANEL_FILE: panel, ZONES_FILE: zones, EDGES_FILE: edges}.items():
        path = processed_dir / name
        frame.to_parquet(path, index=False, compression="zstd")
        checksums[name] = sha256_file(path)
    return checksums
