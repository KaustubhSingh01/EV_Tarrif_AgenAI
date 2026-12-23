"""Checks on the hourly panel, proof of its units, and the data quality report."""

from typing import Any

import numpy as np
import pandas as pd

from ev_tariff.config import DataConfig
from ev_tariff.data.ingest import DataContractError, FloatArray, RawCity

EARTH_RADIUS_KM = 6371.0
PANEL_COLUMNS = {
    "zone_id",
    "timestamp",
    "energy_kwh",
    "pile_hours",
    "occupancy_mean",
    "occupancy_max",
    "pile_count",
    "utilization",
    "price",
    "price_simple",
    "price_moved",
    "over_capacity_readings",
    "is_over_capacity",
    "is_partial_hour",
}


def check_panel(panel: pd.DataFrame, n_zones: int, n_hours: int) -> None:
    """Raise with every broken rule at once, or return quietly."""
    problems: list[str] = []
    if missing := PANEL_COLUMNS - set(panel.columns):
        raise DataContractError(f"Panel columns are missing: {sorted(missing)}")
    if panel["zone_id"].nunique() != n_zones:
        problems.append(f"expected {n_zones} zones, found {panel['zone_id'].nunique()}")
    if len(panel) != n_zones * n_hours:
        problems.append(f"expected {n_zones * n_hours} rows, found {len(panel)}")
    if panel.duplicated(["zone_id", "timestamp"]).any():
        problems.append("some zone and hour pairs are repeated")
    if nulls := int(panel.isna().sum().sum()):
        problems.append(f"{nulls} missing values")
    steps = panel.sort_values(["zone_id", "timestamp"]).groupby("zone_id")["timestamp"].diff()
    if not (steps.dropna() == pd.Timedelta(hours=1)).all():
        problems.append("hours are not evenly spaced within every zone")
    for column in ("energy_kwh", "pile_hours", "occupancy_mean", "price"):
        if (panel[column] < 0).any():
            problems.append(f"{column} has negative values")
    expected_flag = (panel["over_capacity_readings"] > 0) | (
        panel["pile_hours"] > panel["pile_count"] + 1e-9
    )
    if not (panel["is_over_capacity"] == expected_flag).all():
        problems.append("is_over_capacity does not match the readings")
    if not np.allclose(panel["utilization"] * panel["pile_count"], panel["occupancy_mean"]):
        problems.append("utilization is not occupancy divided by pile count")
    if problems:
        raise DataContractError("Panel contract broken: " + "; ".join(problems))


def _quantiles(values: FloatArray, points: tuple[float, ...]) -> dict[str, float]:
    return {f"p{100 * q:g}": float(np.quantile(values, q)) for q in points}


def prove_units(raw: RawCity, panel: pd.DataFrame, config: DataConfig) -> dict[str, Any]:
    """Derive each unit from the data itself and fail if it does not hold."""
    intervals_per_hour = 60 / config.raw_interval_minutes
    slow_only = raw.zones["fast_count"].to_numpy() == 0
    volume, duration = raw.volume_kwh[:, slow_only], raw.duration_h[:, slow_only]
    implied_kw = volume[duration > 0] / duration[duration > 0]
    busy = raw.occupancy > 0
    active_share = raw.duration_h[busy] * intervals_per_hour / raw.occupancy[busy]

    lat = np.radians(raw.zones["la"].to_numpy(dtype=np.float64))
    lon = np.radians(raw.zones["lon"].to_numpy(dtype=np.float64))
    rows, cols = np.nonzero(raw.adjacency)
    half = (
        np.sin((lat[rows] - lat[cols]) / 2) ** 2
        + np.cos(lat[rows]) * np.cos(lat[cols]) * np.sin((lon[rows] - lon[cols]) / 2) ** 2
    )
    map_km = 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(half))
    distance_ratio = raw.distance_km[rows, cols] / map_km

    over_time = panel["pile_hours"] > panel["pile_count"] + 1e-9
    proof: dict[str, Any] = {
        "volume": {
            "unit": "kWh per interval",
            "hourly_rule": "sum",
            "evidence": "energy per active pile-hour in slow-only zones equals a 7 kW charger",
            "slow_only_zones": int(slow_only.sum()),
            "implied_kw": _quantiles(implied_kw, (0.25, 0.5, 0.75, 0.99)),
        },
        "duration": {
            "unit": "pile-hours per interval",
            "hourly_rule": "sum",
            "evidence": "active time never exceeds one hour per pile and hour",
            "hours_above_pile_count": int(over_time.sum()),
            "active_share_of_occupied_time": _quantiles(active_share, (0.5, 0.99)),
        },
        "occupancy": {
            "unit": "piles in use",
            "hourly_rule": "mean and max; utilization is mean / pile count",
            "evidence": "every reading is a whole number",
            "all_whole_numbers": bool((raw.occupancy == np.round(raw.occupancy)).all()),
        },
        "price": {
            "unit": "CNY per kWh",
            "hourly_rule": "volume-weighted mean when volume > 0, otherwise simple mean",
            "evidence": "documented by the dataset authors; the observed range is plausible",
            "range": [float(raw.price.min()), float(raw.price.max())],
        },
        "distance": {
            "unit": "km",
            "evidence": "matches the great-circle distance between zone centres",
            "ratio_to_map_distance": _quantiles(distance_ratio, (0.01, 0.5, 0.99)),
        },
    }
    checks = {
        "volume is kWh": abs(proof["volume"]["implied_kw"]["p50"] / config.slow_charger_kw - 1)
        < 0.05,
        "duration is pile-hours": int(over_time.sum()) == 0,
        "occupancy is a count": proof["occupancy"]["all_whole_numbers"],
        "price is CNY per kWh": raw.price.min() > 0.1 and raw.price.max() < 3,
        "distance is km": abs(proof["distance"]["ratio_to_map_distance"]["p50"] - 1) < 0.02,
    }
    if failed := [name for name, passed in checks.items() if not passed]:
        raise DataContractError(f"Unit checks failed: {failed}")
    proof["checks"] = checks
    return proof


def quality_report(
    raw: RawCity, panel: pd.DataFrame, zones: pd.DataFrame, config: DataConfig
) -> dict[str, Any]:
    n_zones = len(zones)
    piles, edges = int(zones["pile_count"].sum()), int(raw.adjacency.sum())
    first, last = raw.timestamps[0], raw.timestamps[-1]
    found = {
        "zones": n_zones,
        "piles": piles,
        "directed_edges": edges,
        "first_day": first.date(),
        "last_day": last.date(),
    }
    expected = {
        "zones": config.expected_zones,
        "piles": config.expected_piles,
        "directed_edges": config.expected_edges,
        "first_day": config.first_day,
        "last_day": config.last_day,
    }
    if found != expected:
        raise DataContractError(f"This is not the expected dataset: {found} instead of {expected}")

    hour = panel["timestamp"].dt.hour
    dynamic = panel["zone_id"].isin(zones.loc[zones["is_dynamic"], "zone_id"])
    price_by_hour = panel[dynamic].groupby(hour[dynamic])["price_simple"].mean()
    energy_by_hour = panel.groupby(hour)["energy_kwh"].sum()
    over = panel[panel["is_over_capacity"]]
    gap = (panel["price"] - panel["price_simple"]).abs()
    interval_total = raw.volume_kwh.sum(axis=1)

    def zone_list(mask: "pd.Series[bool]") -> list[int]:
        return [int(zone) for zone in zones.loc[mask, "zone_id"]]

    return {
        "dataset": {
            "name": config.dataset_name,
            "timestamps": len(raw.timestamps),
            "first": str(first),
            "last": str(last),
            "timezone": config.timezone,
            **{key: found[key] for key in ("zones", "piles", "directed_edges")},
            "sha256": raw.sha256,
        },
        "units": prove_units(raw, panel, config),
        "time_zone_evidence": {
            "cheapest_hours_in_dynamic_zones": sorted(price_by_hour.nsmallest(8).index.tolist()),
            "dearest_hours_in_dynamic_zones": sorted(price_by_hour.nlargest(5).index.tolist()),
            "busiest_hours": sorted(energy_by_hour.nlargest(8).index.tolist()),
        },
        "panel": {
            "rows": len(panel),
            "hours": len(panel) // n_zones,
            "missing_values": int(panel.isna().sum().sum()),
            "negative_energy": int((panel["energy_kwh"] < 0).sum()),
            "mean_kwh_per_zone_hour": float(panel["energy_kwh"].mean()),
            "max_kwh_per_zone_hour": float(panel["energy_kwh"].max()),
            "zero_energy_share": float((panel["energy_kwh"] == 0).mean()),
        },
        "price_aggregation": {
            "share_of_hours_with_a_change_inside": float(panel["price_moved"].mean()),
            "max_gap_weighted_vs_simple": float(gap.max()),
            "mean_gap_weighted_vs_simple": float(gap.mean()),
        },
        "flags": {
            "nothing_is_clipped": True,
            "over_capacity_hours": len(over),
            "over_capacity_readings": int(panel["over_capacity_readings"].sum()),
            "over_capacity_zones": sorted({int(zone) for zone in over["zone_id"]}),
            "partial_first_hour": bool(panel["is_partial_hour"].any()),
            "first_interval_vs_next_eleven": float(interval_total[0] / interval_total[1:12].mean()),
            "zones_without_any_energy": zone_list(zones["mean_kwh_per_hour"] == 0),
            "zones_mostly_zero": zone_list(zones["zero_hour_share"] > 0.5),
            "flatline_threshold_hours": config.flatline_hours,
            "flatline_zones": int((zones["longest_flat_hours"] >= config.flatline_hours).sum()),
            "power_mismatch_zones": zone_list(zones["power_mismatch"]),
        },
        "zones": {
            "flagged_dynamic": int(zones["is_dynamic"].sum()),
            "price_varies": int(zones["price_varies"].sum()),
            "varies_but_not_flagged": int((zones["price_varies"] & ~zones["is_dynamic"]).sum()),
            "constant_price": int((~zones["price_varies"]).sum()),
            "cbd": int(zones["is_cbd"].sum()),
            "isolated": int((zones["neighbors"] == 0).sum()),
            "share_of_energy_in_dynamic_zones": float(
                panel.loc[dynamic, "energy_kwh"].sum() / panel["energy_kwh"].sum()
            ),
            "pile_count": _quantiles(zones["pile_count"].to_numpy(dtype=np.float64), (0, 0.5, 1)),
            "mean_kwh_per_hour": _quantiles(
                zones["mean_kwh_per_hour"].to_numpy(dtype=np.float64), (0, 0.25, 0.5, 0.75, 1)
            ),
        },
    }
