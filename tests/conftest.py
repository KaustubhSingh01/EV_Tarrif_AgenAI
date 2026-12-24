import os
import shutil
import tempfile
from datetime import timedelta
from pathlib import Path

import pytest

from ev_tariff.artifacts import BENCHMARK_REPORT, FORECAST_REPORT, read_json, write_json
from ev_tariff.config import Config, PathsConfig, load_config
from ev_tariff.data.ingest import RAW_FILES
from ev_tariff.data.panel import CityPanel
from ev_tariff.elasticity.estimate import DemandResponse
from ev_tariff.optimization.policies import Settings
from ev_tariff.pipeline import (
    run_bundle,
    run_elasticity,
    run_forecast,
    run_ingest,
    run_optimize,
)
from ev_tariff.simulation.window import Window, build_window
from tests.synthetic import naive_archive, write_synthetic_city

ROOT = Path(__file__).parents[1]


def pytest_configure() -> None:
    """Keep test files on the project's drive, even in a shell without the D: settings."""
    if Path(tempfile.gettempdir()).drive.casefold() != ROOT.drive.casefold():
        folder = ROOT / "tmp"
        folder.mkdir(exist_ok=True)
        os.environ.setdefault("PYTEST_DEBUG_TEMPROOT", str(folder))


def with_paths(config: Config, raw_dir: Path, work_dir: Path) -> Config:
    paths = PathsConfig(
        raw_dir=raw_dir,
        processed_dir=work_dir / "processed",
        artifacts_dir=work_dir / "artifacts",
        logs_dir=work_dir / "logs",
    )
    return config.model_copy(update={"paths": paths})


@pytest.fixture(scope="session")
def city_config(tmp_path_factory: pytest.TempPathFactory) -> Config:
    """The real configuration, pointed at the synthetic city."""
    work = tmp_path_factory.mktemp("city")
    zones = write_synthetic_city(work / "raw")
    config = load_config()
    data = config.data.model_copy(
        update={
            "expected_zones": len(zones),
            "expected_piles": int((zones["fast_count"] + zones["slow_count"]).sum()),
            "expected_edges": 2 * (len(zones) - 2),
        }
    )
    return with_paths(config.model_copy(update={"data": data}), work / "raw", work)


@pytest.fixture(scope="session")
def city(city_config: Config) -> CityPanel:
    run_ingest(city_config)
    return CityPanel.load(city_config.paths.processed_dir)


@pytest.fixture(scope="session")
def response() -> DemandResponse:
    return DemandResponse("assumed_band", own=(-0.8, -0.2), adjacent_cross=(0.0, 0.25))


@pytest.fixture(scope="session")
def window(city: CityPanel, city_config: Config) -> Window:
    """The six holdout days of the synthetic city with everything known at each midnight."""
    archive = naive_archive(city, city_config.forecast)
    return build_window(city, archive, city_config.forecast.holdout, city_config.pricing)


@pytest.fixture(scope="session")
def settings(city_config: Config) -> Settings:
    return Settings.deployed(city_config.pricing)


@pytest.fixture(scope="session")
def small_config(city_config: Config) -> Config:
    """Three priced days, short fits and small sweeps, so that whole runs take seconds."""
    first = city_config.forecast.holdout[0]
    booster = city_config.forecast.booster.model_copy(update={"rounds": 60})
    forecast = city_config.forecast.model_copy(
        update={"holdout": (first, first + timedelta(days=2)), "booster": booster}
    )
    simulation = city_config.pricing.simulation.model_copy(
        update={
            "tuning_worlds": 5,
            "worlds": 10,
            "stress_own_elasticity": (-1.0, 0.0),
            "risk_grid": (0.0, 0.25),
            "smoothness_grid": (0.3,),
            "peak_multipliers": (1.0, 3.0),
            "grid_shares": (1.0,),
        }
    )
    optimizer = city_config.pricing.optimizer.model_copy(update={"scenario_count": 20})
    pricing = city_config.pricing.model_copy(
        update={"simulation": simulation, "optimizer": optimizer}
    )
    elasticity = city_config.elasticity.model_copy(update={"bootstrap_replicates": 40})
    return city_config.model_copy(
        update={"pricing": pricing, "forecast": forecast, "elasticity": elasticity}
    )


def set_gates(config: Config, passed: bool) -> None:
    """The gates judge the real city. On the synthetic one, the test decides their outcome."""
    for name, keys in ((FORECAST_REPORT, ("tuning", "verdict")), (BENCHMARK_REPORT, ("gate",))):
        report = read_json(config.paths.artifacts_dir / name)
        verdict = report
        for key in keys:
            verdict = verdict[key]
        verdict["passed"] = passed
        write_json(config.paths.artifacts_dir / name, report)


@pytest.fixture(scope="session")
def finished(small_config: Config, tmp_path_factory: pytest.TempPathFactory) -> Config:
    """The synthetic city after every stage, with one saved run."""
    config = with_paths(
        small_config, small_config.paths.raw_dir, tmp_path_factory.mktemp("finished")
    )
    for stage in (run_ingest, run_elasticity, run_forecast, run_optimize):
        stage(config)
    set_gates(config, passed=True)
    run_bundle(config)
    return config


@pytest.fixture
def own_run(finished: Config, tmp_path: Path) -> Config:
    """A private copy of the finished run. The test may damage it or store tariffs beside it."""
    copy = with_paths(finished, finished.paths.raw_dir, tmp_path)
    shutil.copytree(finished.paths.processed_dir, copy.paths.processed_dir)
    shutil.copytree(finished.paths.artifacts_dir, copy.paths.artifacts_dir)
    return copy


@pytest.fixture(scope="session")
def real_config(tmp_path_factory: pytest.TempPathFactory) -> Config:
    config = load_config()
    if not all((config.paths.raw_dir / name).is_file() for name in RAW_FILES):
        pytest.skip("the raw Shenzhen files are not available")
    return with_paths(config, config.paths.raw_dir, tmp_path_factory.mktemp("real"))
