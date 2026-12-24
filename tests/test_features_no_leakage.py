"""Nothing from the target day, or from less than 24 hours before an hour, may reach the model."""

from dataclasses import replace
from datetime import date

import numpy as np
import pytest

from ev_tariff.config import Config
from ev_tariff.data.panel import CityPanel
from ev_tariff.features.build import RECENT_MEAN, DayTable, actual_demand, day_table
from ev_tariff.forecasting.models import fit_quantile
from ev_tariff.forecasting.splits import tuning_folds

DAY = date(2022, 7, 8)


def corrupt(panel: CityPanel, first_row: int, last_row: int | None = None) -> CityPanel:
    """Overwrite every time series in the given rows with nonsense."""
    rng = np.random.default_rng(0)
    rows = slice(first_row, last_row)

    def damage(values: np.ndarray) -> np.ndarray:
        changed = values.copy()
        changed[rows] = rng.uniform(1e3, 1e6, size=changed[rows].shape)
        return changed

    series = ("energy", "price", "posted", "pile_hours", "utilization")
    return replace(panel, **{name: damage(getattr(panel, name)) for name in series})


def assert_identical(
    left: DayTable, right: DayTable, rows: np.ndarray | slice = slice(None)
) -> None:
    assert np.array_equal(left.values[rows], right.values[rows])
    assert np.array_equal(left.level[rows], right.level[rows])
    for name, values in left.baselines.items():
        assert np.array_equal(values[rows], right.baselines[name][rows]), name


def test_sentinel_the_future_changes_nothing(city: CityPanel, city_config: Config) -> None:
    damaged = corrupt(city, first_row=city.rows(DAY, DAY).start)
    fold = next(f for f in tuning_folds(city_config.forecast) if f.score[0] <= DAY <= f.score[-1])
    train_days = [day for day in fold.train if day < DAY]
    predictions = []
    for panel in (city, damaged):
        train = day_table(panel, train_days)
        model = fit_quantile(
            train,
            actual_demand(panel, train_days),
            0.5,
            RECENT_MEAN,
            city_config.forecast.booster,
            seed=1,
        )
        predictions.append((day_table(panel, [DAY]), model))
    (clean_table, clean_model), (damaged_table, damaged_model) = predictions
    assert_identical(clean_table, damaged_table)
    assert np.array_equal(clean_model.predict(clean_table), damaged_model.predict(damaged_table))
    assert clean_model.booster.model_to_string() == damaged_model.booster.model_to_string()


@pytest.mark.parametrize("hour", [0, 5, 12, 22])
def test_inputs_are_at_least_24_hours_old(city: CityPanel, hour: int) -> None:
    midnight = city.rows(DAY, DAY).start
    same_hour_yesterday = midnight - 24 + hour
    clean = day_table(city, [DAY])
    too_fresh = day_table(corrupt(city, same_hour_yesterday + 1), [DAY])
    assert_identical(clean, too_fresh, clean.hour <= hour)
    # Not a vacuous test: the reading exactly 24 hours earlier must matter.
    allowed = day_table(corrupt(city, same_hour_yesterday, same_hour_yesterday + 1), [DAY])
    now = clean.hour == hour
    assert (clean.column("lag_24")[now] != allowed.column("lag_24")[now]).all()


def test_lags_are_real_hours(city: CityPanel) -> None:
    """Finding B1: the old notebook's "24 hour" lag was 2 hours."""
    table = day_table(city, [DAY])
    rows = city.rows(DAY, DAY)
    for name, hours in (("lag_24", 24), ("lag_48", 48), ("lag_72", 72), ("lag_168", 168)):
        expected = city.energy[rows.start - hours : rows.stop - hours].ravel()
        np.testing.assert_allclose(table.column(name) * table.level, expected, rtol=1e-12)
        gap = city.timestamps[rows.start] - city.timestamps[rows.start - hours]
        assert gap.total_seconds() == hours * 3600


def test_training_and_serving_build_the_same_rows(city: CityPanel) -> None:
    days = [date(2022, 7, 6), date(2022, 7, 7), DAY]
    together = day_table(city, days)
    size = 24 * city.n_zones
    for index, day in enumerate(days):
        alone = day_table(city.before(day), [day])  # what the daily job sees at midnight
        rows = slice(index * size, (index + 1) * size)
        assert np.array_equal(together.values[rows], alone.values)
        assert np.array_equal(together.level[rows], alone.level)


def test_inputs_are_finite_for_silent_and_isolated_zones(city: CityPanel) -> None:
    silent = replace(city, energy=city.energy * 0, pile_hours=city.pile_hours * 0)
    silent.energy[:, 0] = 1.0  # one working zone keeps the city total above zero
    assert np.isfinite(day_table(silent, [DAY]).values).all()


def test_short_history_raises(city: CityPanel) -> None:
    with pytest.raises(ValueError, match="needs 7 days of history"):
        day_table(city, [date(2022, 6, 25)])
