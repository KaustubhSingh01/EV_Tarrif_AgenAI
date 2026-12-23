"""Forecast scores. Arrays are hours by zones, in kWh per hour."""

import numpy as np

from ev_tariff.data.panel import FloatArray


def point_scores(actual: FloatArray, predicted: FloatArray) -> dict[str, float]:
    error = predicted - actual
    squared = float((error**2).sum())
    around_zone_mean = float(((actual - actual.mean(axis=0)) ** 2).sum())
    energy = actual.sum(axis=0)
    zone_wape = np.abs(error).sum(axis=0)[energy > 0] / energy[energy > 0]
    return {
        "wape": float(np.abs(error).sum() / energy.sum()),
        "rmse": float(np.sqrt((error**2).mean())),
        "mae": float(np.abs(error).mean()),
        "bias": float(error.sum() / energy.sum()),
        "r2_pooled": 1 - squared / float(((actual - actual.mean()) ** 2).sum()),
        "r2_within_zone": 1 - squared / around_zone_mean,
        "zone_wape_median": float(np.median(zone_wape)),
        "zone_wape_p90": float(np.quantile(zone_wape, 0.9)),
    }


def pinball(actual: FloatArray, predicted: FloatArray, quantile: float) -> float:
    """Mean pinball loss as a share of mean demand."""
    error = actual - predicted
    loss = np.maximum(quantile * error, (quantile - 1) * error)
    return float(loss.sum() / actual.sum())


def interval_scores(
    actual: FloatArray, low: FloatArray, high: FloatArray, coverage: float
) -> dict[str, float]:
    inside = (actual >= low) & (actual <= high)
    width = high - low
    miss = np.maximum(low - actual, 0) + np.maximum(actual - high, 0)
    return {
        "coverage": float(inside.mean()),
        "coverage_weighted_by_energy": float((inside * actual).sum() / actual.sum()),
        "mean_width_kwh": float(width.mean()),
        "width_vs_demand": float(width.sum() / actual.sum()),
        # The interval score rewards narrow intervals and charges for every miss.
        "interval_score": float((width + 2 / (1 - coverage) * miss).sum() / actual.sum()),
    }
