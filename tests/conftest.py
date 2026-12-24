from pathlib import Path

import pytest

from ev_tariff.config import Config, PathsConfig, load_config
from ev_tariff.data.ingest import RAW_FILES
from ev_tariff.data.panel import CityPanel
from ev_tariff.elasticity.estimate import DemandResponse
from ev_tariff.optimization.policies import Settings
from ev_tariff.pipeline import run_ingest
from ev_tariff.simulation.window import Window, build_window
from tests.synthetic import naive_archive, write_synthetic_city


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
def real_config(tmp_path_factory: pytest.TempPathFactory) -> Config:
    config = load_config()
    if not all((config.paths.raw_dir / name).is_file() for name in RAW_FILES):
        pytest.skip("the raw Shenzhen files are not available")
    return with_paths(config, config.paths.raw_dir, tmp_path_factory.mktemp("real"))
