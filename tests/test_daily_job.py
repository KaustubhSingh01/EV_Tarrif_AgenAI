import json
import sqlite3
import subprocess
import sys
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from ev_tariff import daily
from ev_tariff.artifacts import FORECASTER_DIR, LATEST_FILE, TARIFFS_FILE, load_run
from ev_tariff.config import PRICING_FILE, Config
from ev_tariff.daily import NotReadyError, run_daily_job
from ev_tariff.data.panel import CityPanel, FloatArray
from ev_tariff.optimization.policies import price_context, time_of_use_tariff
from ev_tariff.optimization.rules import Yesterday
from ev_tariff.serving.store import DATABASE, Mode, TariffStore
from ev_tariff.simulation.benchmark import STOCHASTIC

FIRST = date(2022, 7, 13)
DAY = timedelta(days=1)
SCRIPT = Path(__file__).parents[1] / "scripts" / "run_daily_job.py"


def store(config: Config) -> TariffStore:
    return TariffStore(config.paths.artifacts_dir / DATABASE, read_only=True)


def stored_price(config: Config, day: date, mode: Mode = "shadow") -> FloatArray:
    panel = CityPanel.load(config.paths.processed_dir)
    previous = store(config).previous(day, mode, panel.zone_ids)
    assert previous is not None
    return previous.price


def test_the_daily_job_repeats_the_benchmark(own_run: Config) -> None:
    """The tariffs that go out are the ones that were judged, bit for bit."""
    run = load_run(own_run.paths.artifacts_dir)
    judged = pd.read_parquet(run.folder / TARIFFS_FILE)
    judged = judged[judged["policy"] == STOCHASTIC]
    for day in (FIRST, FIRST + DAY):
        summary = run_daily_job(own_run, day, "shadow")
        assert summary["solver_status"] == "OPTIMAL" and not summary["fallback_triggered"]
        assert summary["takeover"] == FIRST
        expected = judged.loc[judged["timestamp"].dt.date == day, "price"].to_numpy()
        np.testing.assert_array_equal(stored_price(own_run, day).ravel(), expected)


def test_every_stored_day_is_complete(own_run: Config) -> None:
    summary = run_daily_job(own_run, FIRST, "publish")
    frame = store(own_run).day(FIRST, "publish")
    assert len(frame) == 24 * summary["zones"] == summary["prices"]
    assert not frame.duplicated(["zone_id", "hour"]).any()
    assert np.isfinite(frame.to_numpy(dtype=object)[:, 4:].astype(float)).all()
    assert (frame["low_kwh"] <= frame["forecast_kwh"]).all()
    assert (frame["forecast_kwh"] <= frame["high_kwh"]).all()
    assert store(own_run).day(FIRST, "shadow").empty, "modes are stored apart"
    assert summary["model_run"] == load_run(own_run.paths.artifacts_dir).run_id


def test_the_default_day_follows_the_data(own_run: Config) -> None:
    assert run_daily_job(own_run, None, "shadow")["day"] == date(2022, 7, 19)


# --- Fallback -------------------------------------------------------------------------------


def expected_fallback(config: Config, day: date) -> FloatArray:
    panel = CityPanel.load(config.paths.processed_dir)
    return time_of_use_tariff(price_context(panel, day, day, config.pricing)).price


def test_forced_fallback_stores_the_time_of_use_tariff(own_run: Config) -> None:
    summary = run_daily_job(own_run, FIRST, "publish", force_fallback=True)
    assert summary["fallback_triggered"]
    assert "--force-fallback-test" in summary["fallback_reason"]
    np.testing.assert_array_equal(
        stored_price(own_run, FIRST, "publish"), expected_fallback(own_run, FIRST)
    )
    assert "fallback_rate" in summary["alerts"]


def corrupt_model(config: Config) -> None:
    folder = load_run(config.paths.artifacts_dir).folder / FORECASTER_DIR
    with (folder / "median.txt").open("a", encoding="utf-8") as model:
        model.write("changed")


def lose_all_runs(config: Config) -> None:
    (config.paths.artifacts_dir / LATEST_FILE).unlink()


@pytest.mark.parametrize(
    ("damage", "reason"),
    [(corrupt_model, "does not match its checksum"), (lose_all_runs, "No run has been saved")],
)
def test_without_an_intact_model_the_fallback_goes_out(
    own_run: Config, damage: Callable[[Config], None], reason: str
) -> None:
    damage(own_run)
    summary = run_daily_job(own_run, FIRST, "publish")
    assert summary["fallback_triggered"] and reason in summary["fallback_reason"]
    assert summary["model_run"] is None
    np.testing.assert_array_equal(
        stored_price(own_run, FIRST, "publish"), expected_fallback(own_run, FIRST)
    )
    assert store(own_run).day(FIRST, "publish")["forecast_kwh"].isna().all()


def test_a_forecast_with_gaps_is_not_used(own_run: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    real = daily.Forecaster.predict

    def with_gap(self: daily.Forecaster, table: daily.DayTable) -> object:
        forecast = real(self, table)
        forecast.point[5] = np.nan
        return forecast

    monkeypatch.setattr(daily.Forecaster, "predict", with_gap)
    summary = run_daily_job(own_run, FIRST, "publish")
    assert summary["fallback_triggered"] and "missing values" in summary["fallback_reason"]


def test_the_next_day_continues_from_what_was_stored(own_run: Config) -> None:
    """After a fallback day, the ramp and day-over-day rules start from the fallback prices."""
    run_daily_job(own_run, FIRST, "publish", force_fallback=True)
    summary = run_daily_job(own_run, FIRST + DAY, "publish")
    assert summary["takeover"] == FIRST and not summary["fallback_triggered"]
    panel = CityPanel.load(own_run.paths.processed_dir)
    rules = price_context(panel, FIRST + DAY, FIRST, own_run.pricing).rules
    start = Yesterday.of(stored_price(own_run, FIRST, "publish"))
    assert rules.violations(stored_price(own_run, FIRST + DAY, "publish"), start) == []


# --- Refusals and reruns --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("day", "message"),
    [
        (FIRST - DAY, "trained on data up to 2022-07-12"),
        (date(2022, 6, 20), "needs prices and demand"),
        (date(2022, 7, 21), "needs prices and demand"),
    ],
)
def test_days_that_cannot_be_priced_are_refused(own_run: Config, day: date, message: str) -> None:
    with pytest.raises(NotReadyError, match=message):
        run_daily_job(own_run, day, "publish")
    assert not (own_run.paths.artifacts_dir / DATABASE).exists()


def test_a_rerun_replaces_the_tariff_and_keeps_the_history(own_run: Config) -> None:
    run_daily_job(own_run, FIRST, "publish", force_fallback=True)
    second = run_daily_job(own_run, FIRST, "publish")
    frame = store(own_run).day(FIRST, "publish")
    assert set(frame["job_id"]) == {second["job_id"]}
    assert len(frame) == second["prices"]
    assert [job["fallback_triggered"] for job in store(own_run).recent_jobs(10)] == [0, 1]


def test_a_failed_save_leaves_the_old_tariff(own_run: Config) -> None:
    first = run_daily_job(own_run, FIRST, "publish")
    writer = TariffStore(own_run.paths.artifacts_dir / DATABASE)
    zones = CityPanel.load(own_run.paths.processed_dir).zone_ids
    job = daily.Job(FIRST, "publish", FIRST, "now", None, "OPTIMAL", False, None, 0.0)
    price = np.full((24, zones.size), 1.0)
    price[23, -1] = -1.0  # refused by the database after most rows were written
    with pytest.raises(sqlite3.IntegrityError):
        writer.save(job, zones, {"price": price, "reference_price": price, "limit_kw": price})
    assert set(store(own_run).day(FIRST, "publish")["job_id"]) == {first["job_id"]}
    assert len(store(own_run).recent_jobs(10)) == 1


def test_a_read_only_store_cannot_write(own_run: Config) -> None:
    summary = run_daily_job(own_run, FIRST, "publish")
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        store(own_run).save_monitoring(summary["job_id"], {})


# --- Monitoring and the command line --------------------------------------------------------


def test_monitoring_measures_the_deployed_model(own_run: Config) -> None:
    """Finding B16: the old monitoring file was a copy of the tariff file."""
    first = run_daily_job(own_run, FIRST, "shadow")
    later = run_daily_job(own_run, FIRST + 2 * DAY, "shadow")
    reports = [
        json.loads(store(own_run).job(job["job_id"])["monitoring"]) for job in (first, later)
    ]
    before, after = ({check["check"]: check for check in report["checks"]} for report in reports)
    assert set(before) == {
        "forecast_error_vs_baseline",
        "forecast_error_vs_backtest",
        "interval_coverage",
        "largest_input_shift_psi",
        "fallback_rate",
        "solve_seconds_p95",
        "expected_overload_share",
    }
    assert before["forecast_error_vs_baseline"]["status"] == "not measured"
    assert after["forecast_error_vs_baseline"]["detail"]["days"] == 2
    assert 0 < after["interval_coverage"]["value"] <= 1


def test_the_command_line_reports_success_and_refusal(own_run: Config) -> None:
    folder = own_run.paths.artifacts_dir.parent
    settings = own_run.model_dump(mode="json")
    (folder / PRICING_FILE).write_text(yaml.safe_dump(settings.pop("pricing")), encoding="utf-8")
    (folder / "config.yaml").write_text(yaml.safe_dump(settings), encoding="utf-8")

    def start(*arguments: str) -> subprocess.Popen[str]:
        command = [sys.executable, str(SCRIPT), "--config", str(folder / "config.yaml")]
        pipes = {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE}
        return subprocess.Popen([*command, *arguments], text=True, encoding="utf-8", **pipes)

    good = start("--date", str(FIRST), "--mode", "publish", "--force-fallback-test")
    refused = start("--date", "2022-07-12")
    printed, _ = good.communicate(timeout=60)
    refused.communicate(timeout=60)
    assert good.returncode == 0 and refused.returncode == 1
    summary = json.loads(printed)
    assert summary["fallback_triggered"] and summary["day"] == str(FIRST)
    assert len(store(own_run).day(FIRST, "publish")) == summary["prices"]
    log = (own_run.paths.logs_dir / "daily_job.log").read_text(encoding="utf-8")
    assert "daily_job_refused" in log and "daily_job_done" in log
