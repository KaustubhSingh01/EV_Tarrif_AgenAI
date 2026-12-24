"""Rolling-origin evaluation of the forecast ladder, and the rules that decide what is deployed.

Blocks are scored in time order. For each one, the models are trained on the days before it and the
intervals are calibrated on the out-of-sample predictions of earlier blocks.
"""

from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from itertools import product
from typing import Any

import numpy as np
import pandas as pd

from ev_tariff.config import ForecastConfig
from ev_tariff.data.panel import BoolArray, CityPanel, FloatArray
from ev_tariff.features.build import (
    RECENT_MEAN,
    ZONE_COLUMN,
    DayTable,
    actual_demand,
    day_table,
)
from ev_tariff.forecasting.conformal import Calibration
from ev_tariff.forecasting.metrics import interval_scores, pinball, point_scores
from ev_tariff.forecasting.models import Forecast, Forecaster, QuantileModel, fit_quantile
from ev_tariff.forecasting.neural import NeuralResult
from ev_tariff.forecasting.splits import Block, holdout_block, tuning_folds, unseen_zones

RESIDUAL = "LightGBM, residual"
DIRECT = "LightGBM, direct"
NO_ZONE_ID = "LightGBM, residual, no zone identity"
GRU = "GRU"
MUST_BEAT = ("lag 24 h", "lag 168 h", "7-day same-hour mean")
COVERAGE_RANGE = (0.75, 0.85)
NEURAL_MARGIN = 0.03  # rung 4 must improve both WAPE and RMSE by this much
WORKERS = 6
BOOTSTRAP_DRAWS = 2000


@dataclass(frozen=True)
class ScoredBlock:
    block: Block
    train_rows: int
    actual: FloatArray
    table: DayTable
    points: dict[str, FloatArray]  # every rung of the ladder
    forecast: Forecast
    forecaster: Forecaster


@dataclass(frozen=True)
class Backtest:
    report: dict[str, Any]
    predictions: pd.DataFrame
    forecaster: Forecaster  # the one that was scored on the last block


def _fit_blocks(
    panel: CityPanel, blocks: Sequence[Block], config: ForecastConfig, seed: int, hidden: BoolArray
) -> list[ScoredBlock]:
    """Train every model of every block. Fits are independent, so they run side by side."""
    tail = (1 - config.interval_coverage) / 2
    variants: dict[str, dict[str, Any]] = {
        RESIDUAL: {"quantile": 0.5, "base": RECENT_MEAN},
        DIRECT: {"quantile": 0.5, "base": None},
        NO_ZONE_ID: {"quantile": 0.5, "base": RECENT_MEAN, "without": (ZONE_COLUMN,)},
        "low": {"quantile": tail, "base": RECENT_MEAN},
        "high": {"quantile": 1 - tail, "base": RECENT_MEAN},
    }
    unseen = {f"{name}, zones hidden": variants[name] for name in (RESIDUAL, NO_ZONE_ID)}
    tables, actuals = [], []
    for block in blocks:
        known = panel.before(block.score[0])  # training cannot reach the scored days
        tables.append(day_table(known, block.train))
        actuals.append(actual_demand(known, block.train))

    def train(job: tuple[int, str]) -> QuantileModel:
        index, name = job
        table, actual = tables[index], actuals[index]
        if name in unseen:
            visible = ~hidden[table.zone]
            table, actual = table.select(visible), actual[visible]
        options = (variants | unseen)[name]
        return fit_quantile(table, actual, config=config.booster, seed=seed, **options)

    jobs = list(product(range(len(blocks)), [*variants, *unseen]))
    with ThreadPoolExecutor(WORKERS) as pool:
        models = dict(zip(jobs, pool.map(train, jobs), strict=True))

    scored: list[ScoredBlock] = []
    for index, block in enumerate(blocks):
        table = day_table(panel, block.score)
        forecaster = Forecaster(
            median=models[index, RESIDUAL],
            low=models[index, "low"],
            high=models[index, "high"],
            trained_through=block.train[-1],
        )
        if scored:
            earlier = [item.forecast for item in scored]
            calibration = Calibration.fit(
                actual=np.concatenate([item.actual for item in scored]),
                low=np.concatenate([item.raw_low for item in earlier]),
                high=np.concatenate([item.raw_high for item in earlier]),
                level=np.concatenate([item.level for item in earlier]),
                coverage=config.interval_coverage,
            )
            forecaster = replace(forecaster, calibration=calibration)
        names = [RESIDUAL, DIRECT, NO_ZONE_ID, *unseen]
        scored.append(
            ScoredBlock(
                block=block,
                train_rows=int(actuals[index].size),
                actual=actual_demand(panel, block.score),
                table=table,
                points=table.baselines
                | {name: models[index, name].predict(table) for name in names},
                forecast=forecaster.predict(table),
                forecaster=forecaster,
            )
        )
    return scored


@dataclass(frozen=True)
class _Scores:
    """All predictions for a run of whole days, as hours-by-zones matrices."""

    actual: FloatArray
    points: dict[str, FloatArray]

    @classmethod
    def join(cls, blocks: Sequence[ScoredBlock], n_zones: int) -> "_Scores":
        def stack(parts: list[FloatArray]) -> FloatArray:
            return np.concatenate(parts).reshape(-1, n_zones)

        return cls(
            actual=stack([item.actual for item in blocks]),
            points={
                name: stack([item.points[name] for item in blocks]) for name in blocks[0].points
            },
        )

    def of(self, name: str, hours: BoolArray | slice, zones: BoolArray | slice) -> dict[str, float]:
        return point_scores(self.actual[hours][:, zones], self.points[name][hours][:, zones])


def _against_baselines(scores: _Scores, baselines: Sequence[str], seed: int) -> dict[str, Any]:
    """How much the winner cuts the error of each baseline, with whole days resampled."""
    days = scores.actual.shape[0] // 24
    weights = np.random.default_rng(seed).multinomial(days, [1 / days] * days, BOOTSTRAP_DRAWS)

    def daily_error(name: str) -> FloatArray:
        error = np.abs(scores.points[name] - scores.actual)
        return error.reshape(days, -1).sum(axis=1)

    ours = daily_error(RESIDUAL)
    result = {}
    for name in baselines:
        theirs = daily_error(name)
        draws = 1 - (weights @ ours) / (weights @ theirs)
        result[name] = {
            "wape_cut": float(1 - ours.sum() / theirs.sum()),
            "wape_cut_95": [float(np.quantile(draws, q)) for q in (0.025, 0.975)],
            "days_better": int((ours < theirs).sum()),
            "days": days,
        }
    return result


def _ladder(scores: _Scores, baselines: Sequence[str], seed: int) -> dict[str, Any]:
    everything = slice(None)
    rungs = [*baselines, DIRECT, NO_ZONE_ID, RESIDUAL, *([GRU] if GRU in scores.points else [])]
    return {
        "scores": {name: scores.of(name, everything, everything) for name in rungs},
        "winner_against": _against_baselines(scores, baselines, seed),
    }


def _slices(
    scores: _Scores,
    blocks: Sequence[ScoredBlock],
    panel: CityPanel,
    periods: Mapping[str, list[int]],
) -> dict[str, Any]:
    days = [day for item in blocks for day in item.block.score]
    hour = np.tile(np.arange(24), len(days))
    weekend = np.repeat([day.weekday() >= 5 for day in days], 24)
    cbd = panel.zones["is_cbd"].to_numpy(dtype=bool)
    dynamic = panel.zones["is_dynamic"].to_numpy(dtype=bool)
    everything = slice(None)
    cuts: dict[str, tuple[Any, Any]] = {
        "load peak hours": (np.isin(hour, periods["load_peak"]), everything),
        "other hours": (~np.isin(hour, periods["load_peak"]), everything),
        "weekday": (~weekend, everything),
        "weekend": (weekend, everything),
        "CBD zones": (everything, cbd),
        "other zones": (everything, ~cbd),
        "dynamic-price zones": (everything, dynamic),
        "static-price zones": (everything, ~dynamic),
    }
    return {
        label: {
            name: {metric: scores.of(name, hours, zones)[metric] for metric in ("wape", "rmse")}
            for name in (RESIDUAL, RECENT_MEAN, "7-day same-hour mean", "lag 24 h")
        }
        for label, (hours, zones) in cuts.items()
        if not (isinstance(hours, np.ndarray) and not hours.any())
    }


def _unseen(scores: _Scores, hidden: BoolArray) -> dict[str, Any]:
    labels = {
        "model that never saw these zones": f"{RESIDUAL}, zones hidden",
        "same, without zone identity": f"{NO_ZONE_ID}, zones hidden",
        "model trained on all zones": RESIDUAL,
        RECENT_MEAN: RECENT_MEAN,
        "7-day same-hour mean": "7-day same-hour mean",
        "lag 24 h": "lag 24 h",
        "lag 168 h": "lag 168 h",
    }
    return {
        label: {k: v for k, v in scores.of(name, slice(None), hidden).items() if k != "bias"}
        for label, name in labels.items()
    }


def _intervals(blocks: Sequence[ScoredBlock], config: ForecastConfig) -> dict[str, Any]:
    tail = (1 - config.interval_coverage) / 2

    def scores(items: Sequence[ScoredBlock], calibrated: bool) -> dict[str, float]:
        actual = np.concatenate([item.actual for item in items])
        sides = []
        for side in ("low", "high") if calibrated else ("raw_low", "raw_high"):
            sides.append(np.concatenate([getattr(item.forecast, side) for item in items]))
        low, high = sides
        return interval_scores(actual, low, high, config.interval_coverage) | {
            "pinball_low": pinball(actual, low, tail),
            "pinball_high": pinball(actual, high, 1 - tail),
        }

    calibrated = [item for item in blocks if item.forecaster.calibration]
    result: dict[str, Any] = {
        "by_block": {
            item.block.name: {"raw": scores([item], False)}
            | ({"calibrated": scores([item], True)} if item in calibrated else {})
            for item in blocks
        }
    }
    if calibrated:
        result["calibrated_blocks"] = [item.block.name for item in calibrated]
        result["raw"] = scores(calibrated, False)
        result["calibrated"] = scores(calibrated, True)
    return result


def _verdict(ladder: dict[str, Any], intervals: dict[str, Any]) -> dict[str, Any]:
    scores = ladder["scores"]
    beats = {
        name: all(scores[RESIDUAL][metric] < scores[name][metric] for metric in ("wape", "rmse"))
        for name in (*MUST_BEAT, RECENT_MEAN)
    }
    low, high = COVERAGE_RANGE
    coverage_ok = low <= intervals["calibrated"]["coverage"] <= high
    return {
        "beats_on_wape_and_rmse": beats,
        "coverage_between_75_and_85": coverage_ok,
        "passed": all(beats[name] for name in MUST_BEAT) and coverage_ok,
    }


def _neural_summary(result: NeuralResult, scores: _Scores) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "status": result.status,
        "rule": f"promoted only if WAPE and RMSE are both at least {NEURAL_MARGIN:.0%} better",
        "promoted": False,
    }
    if result.predicted is None:
        return summary
    ours, theirs = (point_scores(scores.actual, scores.points[name]) for name in (RESIDUAL, GRU))
    gains = {metric: 1 - theirs[metric] / ours[metric] for metric in ("wape", "rmse")}
    return summary | {
        "improvement_over_lightgbm": gains,
        "promoted": min(gains.values()) >= NEURAL_MARGIN,
        "training": result.details,
    }


def _prediction_frame(blocks: Sequence[ScoredBlock], panel: CityPanel) -> pd.DataFrame:
    frames = []
    for item in blocks:
        rows = panel.rows(item.block.score[0], item.block.score[-1])
        forecast = item.forecast
        frames.append(
            pd.DataFrame(
                {
                    "timestamp": np.repeat(panel.timestamps[rows].to_numpy(), panel.n_zones),
                    "zone_id": np.tile(panel.zone_ids, len(item.block.score) * 24),
                    "block": item.block.name,
                    "actual_kwh": item.actual,
                    "forecast_kwh": forecast.point,
                    "raw_low_kwh": forecast.raw_low,
                    "raw_high_kwh": forecast.raw_high,
                    "low_kwh": np.nan if forecast.low is None else forecast.low,
                    "high_kwh": np.nan if forecast.high is None else forecast.high,
                    "level_kwh": forecast.level,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def run_backtest(
    panel: CityPanel,
    config: ForecastConfig,
    seed: int,
    periods: Mapping[str, list[int]],
    neural: NeuralResult,
    include_holdout: bool = True,
) -> Backtest:
    folds = tuning_folds(config)
    blocks = [*folds, holdout_block(config)] if include_holdout else folds
    if not include_holdout:
        panel = panel.before(config.holdout[0])
    hidden = unseen_zones(panel, config.unseen_zone_share, seed)
    scored = _fit_blocks(panel, blocks, config, seed, hidden)
    baselines = list(scored[0].table.baselines)

    def evaluate(items: Sequence[ScoredBlock], extra: dict[str, FloatArray]) -> dict[str, Any]:
        scores = _Scores.join(items, panel.n_zones)
        scores.points.update(extra)
        ladder = _ladder(scores, baselines, seed)
        intervals = _intervals(items, config)
        return ladder | {
            "slices": _slices(scores, items, panel, periods),
            "unseen_zones": _unseen(scores, hidden),
            "intervals": intervals,
            "verdict": _verdict(ladder, intervals),
        }

    tuning = scored[: len(folds)]
    extra = {GRU: neural.predicted} if neural.predicted is not None else {}
    tuning_scores = _Scores.join(tuning, panel.n_zones)
    tuning_scores.points.update(extra)
    report: dict[str, Any] = {
        "winner": RESIDUAL,
        "residual_over": RECENT_MEAN,
        "inputs": list(scored[0].table.names),
        "splits": [
            {
                "name": item.block.name,
                "train": [item.block.train[0], item.block.train[-1]],
                "score": [item.block.score[0], item.block.score[-1]],
                "train_rows": item.train_rows,
                "score_rows": int(item.actual.size),
                "shared_days": len(set(item.block.train) & set(item.block.score)),
            }
            for item in scored
        ],
        "hidden_zones": int(hidden.sum()),
        "tuning": evaluate(tuning, extra),
        "tuning_by_fold": {
            item.block.name: {
                name: {
                    metric: point_scores(
                        item.actual.reshape(-1, panel.n_zones),
                        item.points[name].reshape(-1, panel.n_zones),
                    )[metric]
                    for metric in ("wape", "rmse")
                }
                for name in (RESIDUAL, *MUST_BEAT, RECENT_MEAN)
            }
            for item in tuning
        },
        "neural_rung": _neural_summary(neural, tuning_scores),
    }
    if include_holdout:
        report["holdout"] = evaluate(scored[len(folds) :], {})
    return Backtest(report, _prediction_frame(scored, panel), scored[-1].forecaster)
