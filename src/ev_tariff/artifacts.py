"""Generated files: strict JSON, checksums, and runs that are never changed after saving.

A run is one folder with a model, the reports that judged it and a manifest with the SHA-256 of
every file. A small JSON file names the latest run. Nothing is loaded from a run before all of its
files match their checksums.
"""

import hashlib
import json
import logging
import os
import platform
import shutil
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

from ev_tariff import EDITION, __version__
from ev_tariff.logging_utils import get_logger, log_event

QUALITY_REPORT = "data_quality_report.json"
ELASTICITY_REPORT = "elasticity_report.json"
FORECAST_REPORT = "forecast_report.json"
BENCHMARK_REPORT = "optimization_benchmark.json"
PREDICTIONS_FILE = "forecast_predictions.parquet"
INPUT_REFERENCE = "input_reference.json"
PARETO_FILE = "optimization_pareto.csv"
TARIFFS_FILE = "policy_tariffs.parquet"
FORECASTER_DIR = "forecaster"
DASHBOARD_FILE = "dashboard_remastered.html"

RUNS_DIR = "runs"
MANIFEST_FILE = "manifest.json"
LATEST_FILE = "latest_run.json"
LIBRARIES = ("clarabel", "cvxpy", "lightgbm", "numpy", "pandas", "scipy")

logger = get_logger("artifacts")


class ArtifactError(RuntimeError):
    """A saved run is missing, incomplete or no longer what was saved."""


@dataclass(frozen=True)
class Run:
    run_id: str
    folder: Path
    manifest: dict[str, Any]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _plain(value: Any) -> Any:
    """Turn NumPy values into plain Python ones so JSON output is stable."""
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, list | tuple):
        return [_plain(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, date | Path):
        return str(value)
    return value


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write JSON in one step. NaN, infinity and unknown types raise instead of being written."""
    text = json.dumps(_plain(payload), indent=2, ensure_ascii=True, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(text + "\n", encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} does not contain a JSON object")
    return payload


def save_run(
    artifacts_dir: Path, run_id: str, files: Mapping[str, Path], details: Mapping[str, Any]
) -> Run:
    """Copy the files into a new folder with a manifest, then make this run the latest one."""
    folder = artifacts_dir / RUNS_DIR / run_id
    folder.mkdir(parents=True)  # an existing run is never overwritten
    for name, source in files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, folder / name)
    checksums = {name: sha256_file(folder / name) for name in sorted(files)}
    write_json(
        folder / MANIFEST_FILE,
        {"run_id": run_id, "edition": EDITION, **details, "files": checksums},
    )
    return use_run(artifacts_dir, run_id)


def use_run(artifacts_dir: Path, run_id: str) -> Run:
    """Make a saved run the latest one, for example to go back to an earlier model."""
    folder = artifacts_dir / RUNS_DIR / run_id
    if not (folder / MANIFEST_FILE).is_file():
        raise ArtifactError(f"There is no saved run {run_id}")
    _verify(folder, read_json(folder / MANIFEST_FILE)["files"])
    pointer = {"run_id": run_id, "manifest_sha256": sha256_file(folder / MANIFEST_FILE)}
    write_json(artifacts_dir / LATEST_FILE, pointer)
    return load_run(artifacts_dir)


def load_run(artifacts_dir: Path) -> Run:
    """Open the latest run. Raises `ArtifactError` unless every file is exactly as saved."""
    pointer = artifacts_dir / LATEST_FILE
    if not pointer.is_file():
        raise ArtifactError("No run has been saved yet")
    try:
        latest = read_json(pointer)
        folder = artifacts_dir / RUNS_DIR / latest["run_id"]
        _verify(folder, {MANIFEST_FILE: latest["manifest_sha256"]})
        manifest = read_json(folder / MANIFEST_FILE)
        _verify(folder, manifest["files"])
    except (KeyError, TypeError, ValueError) as error:
        raise ArtifactError(f"The latest run cannot be read: {error!r}") from error
    return Run(latest["run_id"], folder, manifest)


def _verify(folder: Path, checksums: Mapping[str, str]) -> None:
    for name, expected in checksums.items():
        if not (folder / name).is_file():
            raise ArtifactError(f"{name} is missing from run {folder.name}")
        if sha256_file(folder / name) != expected:
            raise ArtifactError(f"{name} in run {folder.name} does not match its checksum")


def code_state(repository: Path) -> dict[str, Any]:
    """The commit the code came from, and whether files had changed since."""

    def git(*arguments: str) -> str:
        command = ["git", *arguments]
        done = subprocess.run(
            command, cwd=repository, capture_output=True, text=True, encoding="utf-8", check=True
        )
        return done.stdout.strip()

    try:
        return {
            "git_sha": git("rev-parse", "HEAD"),
            "uncommitted_changes": bool(git("status", "--porcelain")),
        }
    except (OSError, subprocess.CalledProcessError) as error:
        log_event(logger, "git_commit_unknown", logging.WARNING, reason=str(error))
        return {"git_sha": None, "uncommitted_changes": None}


def library_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "ev-tariff": __version__,
        **{name: version(name) for name in LIBRARIES},
    }
