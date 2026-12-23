from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ev_tariff.artifacts import read_json
from ev_tariff.config import Config, load_config
from ev_tariff.data.panel import CityPanel
from ev_tariff.features.build import actual_demand, day_table
from ev_tariff.forecasting.backtest import GRU, MUST_BEAT, RESIDUAL, Backtest, run_backtest
from ev_tariff.forecasting.conformal import Calibration
from ev_tariff.forecasting.metrics import interval_scores, pinball, point_scores
from ev_tariff.forecasting.models import Forecaster
from ev_tariff.forecasting.neural import NeuralResult, build_input, load_result
from ev_tariff.forecasting.splits import Block, holdout_block, tuning_folds, unseen_zones
from ev_tariff.pipeline import FORECAST_REPORT, PREDICTIONS_FILE

PERIODS = {"load_peak": list(range(8)), "price_peak": [10, 11, 14, 15, 16, 17, 18]}
NOT_RUN = NeuralResult("not run")


@pytest.fixture(scope="module")
def quick(city_config: Config) -> Config:
    booster = city_config.forecast.booster.model_copy(update={"rounds": 60})
    forecast = city_config.forecast.model_copy(update={"booster": booster})
    return city_config.model_copy(update={"forecast": forecast})


@pytest.fixture(scope="module")
def backtest(city: CityPanel, quick: Config) -> Backtest:
    return run_backtest(city, quick.forecast, 1, PERIODS, NOT_RUN)


# --- Splits ---------------------------------------------------------------------------------


def test_blocks_use_whole_days_in_order_without_overlap(city: CityPanel, quick: Config) -> None:
    """Finding B12: the old split divided one timestamp between training and test."""
    blocks = [*tuning_folds(quick.forecast), holdout_block(quick.forecast)]
    scored = [day for block in blocks for day in block.score]
    assert scored == sorted(set(scored)), "no day is scored twice"
    for block in blocks:
        assert max(block.train) < min(block.score)
        table = day_table(city, block.score)
        assert table.level.size == len(block.score) * 24 * city.n_zones
        assert np.bincount(table.zone).tolist() == [len(block.score) * 24] * city.n_zones
    assert (blocks[-1].score[0], blocks[-1].score[-1]) == (date(2022, 7, 13), date(2022, 7, 18))


def test_overlapping_block_raises() -> None:
    day = date(2022, 7, 4)
    with pytest.raises(ValueError, match="training days must come before"):
        Block("bad", (day,), (day,))


def test_unseen_zones_are_seeded_and_balanced(city: CityPanel) -> None:
    hidden = unseen_zones(city, 0.34, seed=3)
    assert np.array_equal(hidden, unseen_zones(city, 0.34, seed=3))
    for flag in ("is_cbd", "is_dynamic"):
        groups = city.zones[flag].to_numpy(dtype=bool)
        assert hidden[groups].any() and hidden[~groups].any()


# --- Scores and calibration -----------------------------------------------------------------


def test_point_scores_by_hand() -> None:
    actual = np.array([[10.0, 100.0], [30.0, 100.0]])
    scores = point_scores(actual, np.array([[20.0, 100.0], [30.0, 90.0]]))
    assert scores["wape"] == pytest.approx(20 / 240)
    assert scores["rmse"] == pytest.approx(np.sqrt(200 / 4))
    assert scores["mae"] == pytest.approx(5.0)
    assert scores["bias"] == pytest.approx(0.0)
    assert scores["r2_within_zone"] == pytest.approx(1 - 200 / 200)


def test_interval_scores_by_hand() -> None:
    actual = np.array([1.0, 5.0, 9.0, 5.0])
    scores = interval_scores(actual, np.full(4, 2.0), np.full(4, 8.0), coverage=0.8)
    assert scores["coverage"] == 0.5
    assert scores["mean_width_kwh"] == 6.0
    assert scores["interval_score"] == pytest.approx((4 * 6 + 10 * (1 + 1)) / 20)
    assert pinball(actual, np.full(4, 5.0), 0.9) == pytest.approx((0.1 * 4 + 0.9 * 4) / 20)


@pytest.mark.parametrize("width", [0.3, 3.0], ids=["too narrow", "too wide"])
def test_calibration_restores_coverage_in_every_size_class(width: float) -> None:
    rng = np.random.default_rng(5)

    def sample() -> tuple[np.ndarray, np.ndarray]:
        level = np.exp(rng.uniform(0, 8, size=40_000))
        noise = rng.normal(size=level.size) * np.where(level < 50, 0.5, 0.1)
        return level, level * np.maximum(1 + noise, 0)

    level, actual = sample()
    low, high = level * (1 - 0.1 * width), level * (1 + 0.1 * width)
    calibration = Calibration.fit(actual, low, high, level, coverage=0.8)
    level, actual = sample()
    low, high = calibration.apply(level * (1 - 0.1 * width), level * (1 + 0.1 * width), level)
    inside = (actual >= low) & (actual <= high)
    for size in range(5):
        chosen = np.digitize(level, calibration.edges) == size
        assert inside[chosen].mean() == pytest.approx(0.8, abs=0.03)


def test_calibration_needs_enough_rows() -> None:
    values = np.arange(1.0, 6.0)
    with pytest.raises(ValueError, match="calibration rows"):
        Calibration.fit(values, values, values, values, coverage=0.8)


# --- Backtest -------------------------------------------------------------------------------


def test_backtest_report_is_consistent(backtest: Backtest, city: CityPanel) -> None:
    report, frame = backtest.report, backtest.predictions
    assert [split["shared_days"] for split in report["splits"]] == [0, 0, 0, 0]
    assert frame.groupby("block")["actual_kwh"].size().to_dict() == {
        split["name"]: split["score_rows"] for split in report["splits"]
    }
    assert not frame.duplicated(["timestamp", "zone_id"]).any()
    tuning = frame[frame["block"] != "holdout"]
    error = (tuning["forecast_kwh"] - tuning["actual_kwh"]).abs().sum()
    expected = error / tuning["actual_kwh"].sum()
    assert report["tuning"]["scores"][RESIDUAL]["wape"] == pytest.approx(expected, rel=1e-12)
    first = city.timestamps.get_loc(tuning["timestamp"].iloc[0])
    assert np.array_equal(tuning["actual_kwh"][: city.n_zones], city.energy[first])


def test_intervals_are_ordered_and_calibrated_on_earlier_blocks(backtest: Backtest) -> None:
    frame = backtest.predictions
    assert frame.loc[frame["block"] == "fold 1", "low_kwh"].isna().all()
    rest = frame[frame["block"] != "fold 1"]
    assert (rest["low_kwh"] >= 0).all()
    assert (rest["low_kwh"] <= rest["forecast_kwh"]).all()
    assert (rest["forecast_kwh"] <= rest["high_kwh"]).all()
    assert backtest.report["tuning"]["intervals"]["calibrated_blocks"] == ["fold 2", "fold 3"]


def test_later_blocks_do_not_influence_earlier_ones(
    city: CityPanel, quick: Config, backtest: Backtest
) -> None:
    changed = city.energy.copy()
    changed[city.rows(date(2022, 7, 10), date(2022, 7, 18))] *= 3
    other = run_backtest(replace(city, energy=changed), quick.forecast, 1, PERIODS, NOT_RUN)
    for block in ("fold 1", "fold 2"):
        left, right = (
            result.predictions[result.predictions["block"] == block] for result in (backtest, other)
        )
        pd.testing.assert_frame_equal(left, right, check_exact=True)
    tuning_only = run_backtest(
        city, quick.forecast, 1, PERIODS, NOT_RUN, include_holdout=False
    ).report
    assert "holdout" not in tuning_only
    assert tuning_only["tuning"] == backtest.report["tuning"]


def test_saved_forecaster_predicts_the_same(
    backtest: Backtest, city: CityPanel, tmp_path: Path
) -> None:
    backtest.forecaster.save(tmp_path)
    loaded = Forecaster.load(tmp_path)
    table = day_table(city, [date(2022, 7, 13)])
    ours, theirs = backtest.forecaster.predict(table), loaded.predict(table)
    for name in ("point", "low", "high"):
        assert np.array_equal(getattr(ours, name), getattr(theirs, name)), name
    with pytest.raises(ValueError, match="already seen"):
        loaded.predict(day_table(city, [date(2022, 7, 12)]))


# --- Rung 4 ---------------------------------------------------------------------------------


def test_neural_rung_is_promoted_only_when_clearly_better(city: CityPanel, quick: Config) -> None:
    days = [day for fold in tuning_folds(quick.forecast) for day in fold.score]
    actual = actual_demand(city, days).reshape(-1, city.n_zones)

    def summary(predicted: np.ndarray) -> tuple[bool, dict]:
        result = NeuralResult("scored", predicted, {})
        report = run_backtest(
            city, quick.forecast, 1, PERIODS, result, include_holdout=False
        ).report
        assert GRU in report["tuning"]["scores"]
        return report["neural_rung"]["promoted"], report

    assert summary(actual)[0] is True
    assert summary(np.zeros_like(actual))[0] is False


def test_stale_neural_predictions_are_ignored(
    city: CityPanel, quick: Config, tmp_path: Path
) -> None:
    assert load_result(city, quick.forecast, tmp_path).status == "not run"
    arrays = build_input(city, quick.forecast)
    hours, zones = arrays["target"].shape
    output = {"predicted": np.ones((hours, zones)), "details": "{}"}
    np.savez(tmp_path / "neural_predictions.npz", digest=arrays["digest"], **output)
    fresh = load_result(city, quick.forecast, tmp_path)
    assert fresh.status == "scored" and fresh.predicted is not None
    assert fresh.predicted.shape == (9 * 24, city.n_zones)
    energy = city.energy.copy()
    energy[500] += 1
    changed = replace(city, energy=energy)
    assert load_result(changed, quick.forecast, tmp_path).status == "stale"


# --- Real data ------------------------------------------------------------------------------


@pytest.mark.realdata
def test_saved_report_matches_saved_predictions() -> None:
    artifacts = load_config().paths.artifacts_dir
    if not (artifacts / PREDICTIONS_FILE).is_file():
        pytest.skip("run the forecast stage first")
    report = read_json(artifacts / FORECAST_REPORT)
    frame = pd.read_parquet(artifacts / PREDICTIONS_FILE)
    for section, part in (
        ("tuning", frame[frame["block"] != "holdout"]),
        ("holdout", frame[frame["block"] == "holdout"]),
    ):
        actual, predicted = (
            part[name].to_numpy().reshape(-1, 247) for name in ("actual_kwh", "forecast_kwh")
        )
        scores = report[section]["scores"]
        ours = point_scores(actual, predicted)
        assert scores[RESIDUAL] == pytest.approx(ours, rel=1e-12)
        for name in MUST_BEAT:
            assert scores[RESIDUAL]["wape"] < scores[name]["wape"]
            assert scores[RESIDUAL]["rmse"] < scores[name]["rmse"]
