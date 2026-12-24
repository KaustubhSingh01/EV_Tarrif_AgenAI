import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from ev_tariff.artifacts import (
    BENCHMARK_REPORT,
    ELASTICITY_REPORT,
    FORECASTER_DIR,
    LATEST_FILE,
    MANIFEST_FILE,
    RUNS_DIR,
    ArtifactError,
    code_state,
    load_run,
    read_json,
    save_run,
    sha256_file,
    use_run,
    write_json,
)
from ev_tariff.config import Config
from ev_tariff.forecasting.models import Forecaster
from ev_tariff.pipeline import run_bundle
from tests.conftest import set_gates


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    """An artifacts folder with one saved run of two small files."""
    for name in ("one.txt", "two.txt"):
        (tmp_path / name).write_text(name, encoding="utf-8")
    files = {"one.txt": tmp_path / "one.txt", "model/two.txt": tmp_path / "two.txt"}
    save_run(tmp_path / "artifacts", "first", files, {"metrics": {"wape": 0.1}})
    return tmp_path / "artifacts"


def test_a_saved_run_opens_with_verified_files(folder: Path) -> None:
    run = load_run(folder)
    assert run.run_id == "first" == run.manifest["run_id"]
    assert run.manifest["edition"] == "remastered"
    assert run.manifest["metrics"] == {"wape": 0.1}
    assert run.manifest["files"] == {
        name: sha256_file(run.folder / name) for name in ("model/two.txt", "one.txt")
    }


def edit(name: str, text: str) -> Callable[[Path], None]:
    return lambda folder: (folder / name).write_text(text, encoding="utf-8") and None


RUN = f"{RUNS_DIR}/first"


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (edit(f"{RUN}/one.txt", "changed"), "one.txt in run first does not match"),
        (edit(f"{RUN}/model/two.txt", ""), "two.txt in run first does not match"),
        (edit(f"{RUN}/{MANIFEST_FILE}", "{}"), f"{MANIFEST_FILE} in run first does not match"),
        (lambda folder: (folder / RUN / "one.txt").unlink(), "one.txt is missing"),
        (lambda folder: shutil.rmtree(folder / RUN), f"{MANIFEST_FILE} is missing"),
        (lambda folder: (folder / LATEST_FILE).unlink(), "No run has been saved yet"),
        (edit(LATEST_FILE, "not json"), "cannot be read"),
        (edit(LATEST_FILE, "[]"), "cannot be read"),
        (edit(LATEST_FILE, '{"run_id": "first"}'), "cannot be read"),
    ],
)
def test_a_damaged_run_is_never_loaded(
    folder: Path, damage: Callable[[Path], None], message: str
) -> None:
    damage(folder)
    with pytest.raises(ArtifactError, match=message):
        load_run(folder)


def test_a_run_is_never_overwritten(folder: Path) -> None:
    before = sha256_file(folder / RUN / "one.txt")
    with pytest.raises(FileExistsError):
        save_run(folder, "first", {"one.txt": folder / LATEST_FILE}, {})
    assert sha256_file(folder / RUN / "one.txt") == before
    assert load_run(folder).run_id == "first"


def test_going_back_to_an_earlier_run(folder: Path) -> None:
    source = folder / RUN / "one.txt"
    save_run(folder, "second", {"one.txt": source}, {})
    assert load_run(folder).run_id == "second"
    assert use_run(folder, "first").run_id == load_run(folder).run_id == "first"
    source.write_text("changed", encoding="utf-8")
    use_run(folder, "second")
    for wanted, message in (("first", "does not match"), ("third", "no saved run third")):
        with pytest.raises(ArtifactError, match=message):
            use_run(folder, wanted)
    assert load_run(folder).run_id == "second", "a refused run does not become the latest"


def test_a_failed_save_keeps_the_previous_run(folder: Path) -> None:
    with pytest.raises(FileNotFoundError):
        save_run(folder, "second", {"missing.txt": folder / "missing.txt"}, {})
    assert load_run(folder).run_id == "first"


def test_code_state_outside_a_repository_is_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    assert code_state(tmp_path) == {"git_sha": None, "uncommitted_changes": None}
    assert "git_commit_unknown" in caplog.text


# --- The bundle stage -----------------------------------------------------------------------


def test_the_manifest_describes_the_run(finished: Config) -> None:
    manifest = load_run(finished.paths.artifacts_dir).manifest
    assert manifest["config_digest"] == finished.digest()
    assert manifest["run_id"].endswith(finished.digest()[:8])
    assert set(manifest["dataset"]["sha256"]) >= {"volume.csv", "price.csv"}
    assert manifest["inputs"] and manifest["versions"]["cvxpy"] and manifest["created_utc"]
    assert manifest["gates"] == {"forecast": True, "optimization": True}
    assert 0 < manifest["metrics"]["holdout_wape"] < 1
    models = [name for name in manifest["files"] if name.startswith(FORECASTER_DIR)]
    assert len(models) == 4, "three quantile models and their description"


def test_the_saved_model_is_the_one_that_was_scored(finished: Config) -> None:
    artifacts = finished.paths.artifacts_dir
    saved = Forecaster.load(load_run(artifacts).folder / FORECASTER_DIR)
    assert saved.trained_through < finished.forecast.holdout[0]


def rewrite(path: Path, change: Callable[[dict[str, Any]], Any]) -> None:
    report = read_json(path)
    change(report)
    write_json(path, report)


def test_a_run_needs_every_gate(own_run: Config) -> None:
    set_gates(own_run, passed=False)
    with pytest.raises(ArtifactError, match="only after every gate has passed"):
        run_bundle(own_run)


def test_a_run_refuses_reports_from_another_configuration(own_run: Config) -> None:
    artifacts = own_run.paths.artifacts_dir
    rewrite(artifacts / ELASTICITY_REPORT, lambda report: report.update(config_digest="other"))
    rewrite(artifacts / BENCHMARK_REPORT, lambda report: report.pop("config_digest"))
    with pytest.raises(ArtifactError, match=f"{ELASTICITY_REPORT}, {BENCHMARK_REPORT}"):
        run_bundle(own_run)


def test_a_run_refuses_changed_data(own_run: Config) -> None:
    name = "zones_metadata.parquet"
    path = own_run.paths.processed_dir / name
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(ArtifactError, match=f"{name} changed after it was checked"):
        run_bundle(own_run)


def test_alert_limits_and_paths_do_not_change_the_digest(finished: Config, tmp_path: Path) -> None:
    alerts = finished.operations.alerts.model_copy(update={"fallback_rate": 0.5})
    operations = finished.operations.model_copy(update={"alerts": alerts})
    paths = finished.paths.model_copy(update={"artifacts_dir": tmp_path})
    same = finished.model_copy(update={"operations": operations, "paths": paths})
    assert same.digest() == finished.digest()
    assert finished.model_copy(update={"seed": 1}).digest() != finished.digest()


def test_reports_are_strict_json(finished: Config) -> None:
    run = load_run(finished.paths.artifacts_dir)

    def refuse(token: str) -> None:
        raise AssertionError(f"{token} is not JSON")

    for path in run.folder.glob("*.json"):
        json.loads(path.read_text(encoding="utf-8"), parse_constant=refuse)
