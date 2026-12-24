import shutil
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ev_tariff.artifacts import read_json
from ev_tariff.config import Config
from ev_tariff.data.ingest import DataContractError, RawCity, build_hourly_panel, load_raw
from ev_tariff.data.panel import PANEL_FILE, CityPanel
from ev_tariff.data.quality import check_panel, prove_units
from ev_tariff.pipeline import QUALITY_REPORT, run_ingest
from tests.conftest import with_paths
from tests.synthetic import FLAT_ZONE, OVERFULL_READINGS, OVERFULL_ZONE, SPARSE_ZONE


@pytest.fixture(scope="module")
def panel(city: CityPanel, city_config: Config) -> pd.DataFrame:
    return pd.read_parquet(city_config.paths.processed_dir / PANEL_FILE)


@pytest.fixture(scope="module")
def raw(city_config: Config) -> RawCity:
    return load_raw(city_config.paths.raw_dir, city_config.data)


def test_panel_shape_spacing_and_keys(panel: pd.DataFrame) -> None:
    check_panel(panel, n_zones=12, n_hours=720)
    assert len(panel) == 12 * 720
    assert not panel.duplicated(["zone_id", "timestamp"]).any()
    steps = panel.groupby("zone_id")["timestamp"].diff().dropna().unique()
    assert list(steps) == [pd.Timedelta(hours=1)]
    assert panel.isna().sum().sum() == 0


def test_hours_are_local_time(city: CityPanel, city_config: Config) -> None:
    """Finding B2: read as UTC, the cheap hours after midnight would move to the afternoon."""
    report = read_json(city_config.paths.artifacts_dir / QUALITY_REPORT)
    assert report["dataset"]["timezone"] == "Asia/Shanghai"
    assert report["time_zone_evidence"]["cheapest_hours_in_dynamic_zones"] == list(range(8))
    dynamic = city.posted[:, city.zones["is_dynamic"].to_numpy(dtype=bool)].mean(axis=1)
    by_hour = dynamic.reshape(-1, 24).mean(axis=0)
    assert by_hour[:8].max() < by_hour[8:].min()


def test_hourly_totals_match_the_raw_files(panel: pd.DataFrame, raw: RawCity) -> None:
    energy = panel.groupby("zone_id")["energy_kwh"].sum().to_numpy()
    np.testing.assert_allclose(energy, raw.volume_kwh.sum(axis=0), rtol=1e-12)
    pile_hours = panel.groupby("zone_id")["pile_hours"].sum().to_numpy()
    np.testing.assert_allclose(pile_hours, raw.duration_h.sum(axis=0), rtol=1e-12)


def test_price_is_volume_weighted_only_when_energy_flows(raw: RawCity, city_config: Config) -> None:
    volume, price = raw.volume_kwh.copy(), raw.price.copy()
    price[0:12, 0] = [0.5] * 6 + [1.0] * 6
    volume[0:12, 0] = [3.0] * 6 + [1.0] * 6
    price[12:24, 0] = [0.5] * 6 + [1.0] * 6
    volume[12:24, 0] = 0.0
    changed = RawCity(**{**raw.__dict__, "volume_kwh": volume, "price": price})
    rows = build_hourly_panel(changed, city_config.data).iloc[:2]
    assert rows["price"].tolist() == pytest.approx([0.625, 0.75])
    assert rows["price_simple"].tolist() == pytest.approx([0.75, 0.75])
    assert rows["price_moved"].all()


def test_over_capacity_is_flagged_and_not_clipped(panel: pd.DataFrame) -> None:
    over = panel[panel["is_over_capacity"]]
    assert set(over["zone_id"]) == {OVERFULL_ZONE}
    assert over["over_capacity_readings"].sum() == OVERFULL_READINGS
    assert over["utilization"].max() > 1


def test_report_names_every_injected_problem(city: CityPanel, city_config: Config) -> None:
    report = read_json(city_config.paths.artifacts_dir / QUALITY_REPORT)
    flags = report["flags"]
    assert flags["over_capacity_zones"] == [OVERFULL_ZONE]
    assert flags["zones_mostly_zero"] == [SPARSE_ZONE]
    assert flags["flatline_zones"] >= 1
    assert flags["nothing_is_clipped"] is True
    flat = city.zones.set_index("zone_id")["longest_flat_hours"]
    assert flat[FLAT_ZONE] >= 16
    assert all(report["units"]["checks"].values())


def test_ingest_is_reproducible(city_config: Config, tmp_path: Path) -> None:
    runs = [
        run_ingest(with_paths(city_config, city_config.paths.raw_dir, tmp_path / name))
        for name in ("a", "b")
    ]
    assert runs[0] == runs[1]


def test_wrong_units_are_rejected(raw: RawCity, city_config: Config) -> None:
    in_wh = RawCity(**{**raw.__dict__, "volume_kwh": raw.volume_kwh * 1000})
    panel = build_hourly_panel(in_wh, city_config.data)
    with pytest.raises(DataContractError, match="volume is kWh"):
        prove_units(in_wh, panel, city_config.data)


def _drop_a_row(path: Path) -> None:
    frame = pd.read_csv(path, encoding="utf-8-sig")
    frame.drop(index=5).to_csv(path, index=False)


def _blank_a_cell(path: Path) -> None:
    frame = pd.read_csv(path)
    frame.iloc[3, 2] = np.nan
    frame.to_csv(path, index=False)


def _swap_two_zones(path: Path) -> None:
    frame = pd.read_csv(path)
    columns = list(frame.columns)
    columns[1], columns[2] = columns[2], columns[1]
    frame[columns].to_csv(path, index=False)


@pytest.mark.parametrize(
    ("file", "damage", "message"),
    [
        ("time.csv", _drop_a_row, "not evenly spaced"),
        ("price.csv", _drop_a_row, "one row per timestamp"),
        ("volume.csv", _blank_a_cell, "missing or infinite"),
        ("occupancy.csv", _swap_two_zones, "different order"),
        ("adj.csv", _swap_two_zones, "same zones"),
    ],
)
def test_damaged_files_are_rejected(
    city_config: Config, tmp_path: Path, file: str, damage, message: str
) -> None:
    raw_dir = tmp_path / "raw"
    shutil.copytree(city_config.paths.raw_dir, raw_dir)
    damage(raw_dir / file)
    with pytest.raises(DataContractError, match=message):
        load_raw(raw_dir, city_config.data)


def test_missing_file_is_named(city_config: Config, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"volume\.csv"):
        load_raw(tmp_path, city_config.data)


def test_another_dataset_is_rejected(city_config: Config, tmp_path: Path) -> None:
    data = city_config.data.model_copy(update={"expected_piles": 1})
    config = with_paths(
        city_config.model_copy(update={"data": data}), city_config.paths.raw_dir, tmp_path
    )
    with pytest.raises(DataContractError, match="not the expected dataset"):
        run_ingest(config)


def test_broken_panel_reports_all_problems(panel: pd.DataFrame) -> None:
    broken = panel.copy()
    broken.loc[0, "energy_kwh"] = -1.0
    broken.loc[1, "is_over_capacity"] = True
    with pytest.raises(DataContractError, match=r"negative values.*is_over_capacity"):
        check_panel(broken, n_zones=12, n_hours=720)


def test_matrices_line_up_with_the_table(city: CityPanel, panel: pd.DataFrame) -> None:
    lookup = panel.set_index(["zone_id", "timestamp"])["energy_kwh"]
    for row, column in [(0, 0), (100, 5), (719, 11)]:
        key = (city.zone_ids[column], city.timestamps[row])
        assert city.energy[row, column] == lookup[key]
    assert city.adjacency.sum() == 20
    assert (city.adjacency == city.adjacency.T).all()


def test_before_hides_the_day_itself(city: CityPanel) -> None:
    known = city.before(date(2022, 7, 13))
    assert known.timestamps[-1] == pd.Timestamp("2022-07-12 23:00")
    window = city.between(date(2022, 7, 13), date(2022, 7, 18))
    assert window.n_hours == 6 * 24
    assert window.timestamps[0] == pd.Timestamp("2022-07-13 00:00")


@pytest.mark.realdata
def test_real_panel_contract(real_config: Config) -> None:
    report = run_ingest(real_config)
    panel = pd.read_parquet(real_config.paths.processed_dir / PANEL_FILE)
    check_panel(panel, n_zones=247, n_hours=720)
    assert len(panel) == 177_840
    assert report["dataset"]["piles"] == 18_061
    assert report["dataset"]["directed_edges"] == 1_006
    assert report["units"]["volume"]["implied_kw"]["p50"] == pytest.approx(7.0, rel=1e-3)
    assert report["time_zone_evidence"]["cheapest_hours_in_dynamic_zones"] == list(range(8))
    assert report["flags"]["over_capacity_zones"] == [715]
    assert report["flags"]["over_capacity_readings"] == 159
    assert report["zones"]["flagged_dynamic"] == 57
    assert report["zones"]["price_varies"] == 108
    rounding = 1e-9  # a weighted mean of equal prices can differ in the last digit
    assert panel["price"].between(0.25 - rounding, 1.47 + rounding).all()
    assert (panel["energy_kwh"] >= 0).all()
