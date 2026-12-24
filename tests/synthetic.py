"""A small made-up city, written in the exact file layout of the real dataset.

Nothing here comes from the real data. The zone list is in fixtures/synthetic_zones.csv. The time
series are generated from it with a fixed seed, so tests and CI never need the raw files.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from ev_tariff.config import ForecastConfig
from ev_tariff.data.panel import CityPanel
from ev_tariff.forecasting.splits import holdout_block, tuning_folds
from ev_tariff.optimization.robust import DayForecast
from ev_tariff.simulation.window import ForecastArchive

ZONES_CSV = Path(__file__).parent / "fixtures" / "synthetic_zones.csv"
FIRST_DAY = "2022-06-19"
N_DAYS = 30
PER_HOUR = 12
TRUE_ELASTICITY = -0.6

FLAT_ZONE, SPARSE_ZONE, OVERFULL_ZONE = 105, 108, 112
OVERFULL_READINGS = 25
# 24 hourly multipliers, starting at midnight
LOAD_SHAPE = np.repeat([1.4, 0.9, 0.65, 1.05, 0.75, 0.9], [8, 1, 3, 2, 5, 5])
PRICE_SHAPE = np.repeat([0.8, 1.0, 1.2, 1.0, 1.2, 1.0], [8, 2, 2, 2, 5, 5])


def haversine_km(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    lat, lon = np.radians(lat), np.radians(lon)
    half = (
        np.sin((lat[:, None] - lat) / 2) ** 2
        + np.cos(lat[:, None]) * np.cos(lat) * np.sin((lon[:, None] - lon) / 2) ** 2
    )
    return 2 * 6371.0 * np.arcsin(np.sqrt(half))


def synthetic_prices(zones: pd.DataFrame, n_days: int = N_DAYS) -> np.ndarray:
    """Hourly prices. Each dynamic zone changes its daily schedule twice, on its own days."""
    base = zones["base_price"].to_numpy()
    prices = np.tile(base, (n_days * 24, 1))
    for order, column in enumerate(np.flatnonzero(zones["is_dynamic"])):
        for day in range(n_days):
            changes = (day >= 8 + 2 * order) + (day >= 15 + 2 * order)
            stretch = (1.0, 0.5, 1.3)[changes]
            shape = 1 + (PRICE_SHAPE - 1) * stretch
            prices[day * 24 : (day + 1) * 24, column] = base[column] * shape
    return prices


def synthetic_demand(zones: pd.DataFrame, prices: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_hours, n_zones = prices.shape
    hour = np.arange(n_hours) % 24
    day = np.arange(n_hours) // 24
    weekend = ((day + 6) % 7) >= 5
    level = np.zeros((n_hours, n_zones))
    shocks = rng.normal(0, 0.04, size=(n_hours, n_zones))
    for step in range(1, n_hours):
        level[step] = 0.95 * level[step - 1] + shocks[step]
    trend = 1 + 0.004 * day
    calendar = LOAD_SHAPE[hour] * (1 + 0.08 * weekend) * trend
    response = (prices / zones["base_price"].to_numpy()) ** TRUE_ELASTICITY
    noise = np.exp(rng.normal(0, 0.05, size=(n_hours, n_zones)))
    demand = zones["scale_kwh"].to_numpy() * calendar[:, None] * np.exp(level) * response * noise
    sparse = zones["zone_id"].to_numpy() == SPARSE_ZONE
    demand[:, sparse] *= rng.random((n_hours, 1)) < 0.4
    flat = zones["zone_id"].to_numpy() == FLAT_ZONE
    demand[200:216, flat] = demand[200, flat]
    return demand


def write_synthetic_city(raw_dir: Path, seed: int = 7) -> pd.DataFrame:
    """Create the raw files and return the zone table they were built from."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    zones = pd.read_csv(ZONES_CSV)
    ids = zones["zone_id"].tolist()
    piles = (zones["fast_count"] + zones["slow_count"]).to_numpy()
    prices = synthetic_prices(zones)
    demand = synthetic_demand(zones, prices, seed)
    rng = np.random.default_rng(seed + 1)

    split = rng.dirichlet(np.full(PER_HOUR, 200.0), size=demand.shape).transpose(0, 2, 1)
    flat = zones["zone_id"].to_numpy() == FLAT_ZONE
    split[:, :, flat] = 1 / PER_HOUR
    volume = (demand[:, None, :] * split).reshape(-1, len(ids))
    fast_share = (zones["fast_count"] / piles).to_numpy()
    volume = np.minimum(volume, piles / PER_HOUR * 0.9 * (7 + 53 * fast_share))
    duration = volume / (7.0 + 53.0 * fast_share)
    occupancy = np.minimum(np.ceil(duration * PER_HOUR / 0.9), piles)
    occupancy[1000 : 1000 + OVERFULL_READINGS, ids.index(OVERFULL_ZONE)] = piles[-1] + 3

    stamps = pd.date_range(FIRST_DAY, periods=len(volume), freq="5min")
    clock = {
        name: getattr(stamps, name) for name in ("month", "day", "year", "hour", "minute", "second")
    }
    pd.DataFrame(clock).to_csv(raw_dir / "time.csv", index=False, encoding="utf-8-sig")
    series = {
        "volume": volume,
        "duration": duration,
        "occupancy": occupancy.astype(int),
        "price": np.repeat(prices, PER_HOUR, axis=0),
    }
    for name, values in series.items():
        frame = pd.DataFrame(values, columns=ids)
        frame.insert(0, "timestamp", np.arange(1, len(frame) + 1))
        frame.to_csv(raw_dir / f"{name}.csv", index=False, float_format="%.9f")

    adjacency = np.eye(len(ids), dtype=int)
    for left in range(len(ids) - 2):  # a chain of neighbours; the last zone is isolated
        adjacency[left, left + 1] = adjacency[left + 1, left] = 1
    square = pd.DataFrame(adjacency, columns=ids)
    square.insert(0, "node_id", ids)
    square.to_csv(raw_dir / "adj.csv", index=False)
    km = haversine_km(zones["lat"].to_numpy(), zones["lon"].to_numpy())
    pd.DataFrame(np.where(adjacency - np.eye(len(ids)) > 0, km, 0.0), columns=ids).to_csv(
        raw_dir / "distance.csv"
    )
    pd.DataFrame(
        {
            "num": np.arange(1, len(ids) + 1),
            "grid": ids,
            "count": piles,
            "fast_count": zones["fast_count"],
            "slow_count": zones["slow_count"],
            "area": 1.0,
            "lon": zones["lon"],
            "la": zones["lat"],
            "CBD": zones["is_cbd"],
            "dynamic_pricing": zones["is_dynamic"],
        }
    ).to_csv(raw_dir / "information.csv", index=False)
    return zones


def naive_archive(city: CityPanel, config: ForecastConfig) -> ForecastArchive:
    """Out-of-sample forecasts without any model: the average of the seven days before."""
    blocks = [*tuning_folds(config), holdout_block(config)]
    days = [day for block in blocks for day in block.score]
    first = city.rows(days[0], days[0]).start
    energy = city.energy.reshape(-1, 24, city.n_zones)
    start = first // 24
    point = np.stack(
        [energy[day - 7 : day].mean(axis=0) for day in range(start, start + len(days))]
    )
    level = np.broadcast_to(point.mean(axis=1, keepdims=True), point.shape)
    return ForecastArchive(
        days=tuple(days),
        blocks=tuple(block.name for block in blocks for _ in block.score),
        actual=energy[start : start + len(days)],
        forecast=DayForecast(point, 0.85 * point, 1.15 * point, np.asarray(level)),
    )
