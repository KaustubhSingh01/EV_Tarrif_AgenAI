"""Promises about the repository itself: what is tracked, shipped and checked."""

import json
import re
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parents[1]
LOCAL_ONLY = ("data/", "models/", "artifacts/", "logs/", "EV_Tarrif_AgenAI/")
GENERATED = {
    ".db",
    ".env",
    ".joblib",
    ".log",
    ".npy",
    ".npz",
    ".parquet",
    ".pkl",
    ".pt",
    ".pyc",
    ".sqlite",
    ".whl",
    ".xlsx",
    ".zip",
}
LARGEST_FILE = 2_000_000
IMAGE_CONTENT = {"pyproject.toml", "uv.lock", "src", "configs", "scripts/run_daily_job.py"}


@pytest.fixture(scope="module")
def tracked() -> list[str]:
    if not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    listing = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True)
    return [name for name in listing.stdout.decode("utf-8").split("\0") if name]


def ignored(path: str) -> bool:
    return subprocess.run(["git", "check-ignore", "--quiet", path], cwd=ROOT).returncode == 0


# --- What is tracked ------------------------------------------------------------------------


def test_no_data_model_or_report_is_tracked(tracked: list[str]) -> None:
    """Finding B10: one careless `git add` would have committed a 1.4 GB model."""
    assert [name for name in tracked if name.startswith(LOCAL_ONLY)] == []
    assert [name for name in tracked if Path(name).suffix.lower() in GENERATED] == []
    present = [name for name in tracked if (ROOT / name).is_file()]
    assert [name for name in present if (ROOT / name).stat().st_size > LARGEST_FILE] == []


@pytest.mark.parametrize(
    "path",
    [
        "data/raw/volume.csv",
        "models/stage2_rf_demand_model.pkl",
        "artifacts/runs/one/manifest.json",
        "logs/pipeline.log",
        "EV_Tarrif_AgenAI/readme.md",
        "src/model.pkl",
        ".env",
        ".venv/pyvenv.cfg",
    ],
)
def test_ignore_rules_cover_local_files(tracked: list[str], path: str) -> None:
    assert ignored(path)


def test_ignore_rules_do_not_hide_source_code(tracked: list[str]) -> None:
    """An unanchored `data/` rule would also drop the package that reads the data."""
    assert not ignored("src/ev_tariff/data/new_module.py")
    assert "src/ev_tariff/data/panel.py" in tracked


def test_code_and_settings_name_no_drive(tracked: list[str]) -> None:
    drive = re.compile(r"\b[A-Za-z]:[\\/]")
    checked = [
        name
        for name in tracked
        if Path(name).suffix in {".py", ".toml", ".yaml", ".yml", ".html"} or name == "Dockerfile"
    ]
    assert len(checked) > 40
    found = [name for name in checked if drive.search((ROOT / name).read_text(encoding="utf-8"))]
    assert found == []


def test_temporary_files_stay_on_the_project_drive(tmp_path: Path) -> None:
    assert tmp_path.drive.casefold() == ROOT.drive.casefold()


def test_the_edition_has_one_name(tracked: list[str]) -> None:
    other = re.compile(r"\b" + "v" + r"2\b", re.IGNORECASE)
    texts = [name for name in tracked if not name.startswith("legacy/") and name != "uv.lock"]
    found = [name for name in texts if other.search((ROOT / name).read_text(encoding="utf-8"))]
    assert found == []


# --- The container image --------------------------------------------------------------------


@pytest.fixture(scope="module")
def dockerfile() -> list[list[str]]:
    """Instructions as lists of words, comments removed and continued lines joined."""
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    text = re.sub(r"^\s*#.*\n", "", text, flags=re.MULTILINE).replace("\\\n", " ")
    return [line.split() for line in text.splitlines() if line.strip()]


def test_the_image_has_two_stages_on_the_same_base(dockerfile: list[list[str]]) -> None:
    stages = [words[1] for words in dockerfile if words[0] == "FROM"]
    assert stages == ["python:3.12-slim"] * 2, "the environment only works with the same Python"


def test_the_image_does_not_run_as_root(dockerfile: list[list[str]]) -> None:
    names = [words[0] for words in dockerfile]
    last_stage = dockerfile[len(names) - names[::-1].index("FROM") :]
    order = [words[0] for words in last_stage]
    users = [words[1] for words in last_stage if words[0] == "USER"]
    assert users and users[-1] not in ("root", "0")
    assert order.index("USER") < order.index("CMD")


def test_the_image_contains_only_code_and_settings(dockerfile: list[list[str]]) -> None:
    copies = [words[1:-1] for words in dockerfile if words[0] == "COPY"]
    sources = {name for copy in copies if not copy[0].startswith("--from") for name in copy}
    assert sources == IMAGE_CONTENT
    assert all((ROOT / name).exists() for name in sources)
    rules = (ROOT / ".dockerignore").read_text(encoding="utf-8").split("\n")
    rules = [rule for rule in rules if rule and not rule.startswith("#")]
    assert rules[0] == "*"
    assert {rule[1:].rstrip("/") for rule in rules if rule.startswith("!")} == IMAGE_CONTENT


def test_the_image_serves_the_api(dockerfile: list[list[str]]) -> None:
    instructions = {words[0]: " ".join(words[1:]) for words in dockerfile}
    assert instructions["EXPOSE"] == "8000"
    assert ":8000/health" in instructions["HEALTHCHECK"]
    # Docker silently runs a malformed list through a shell, so both must be valid JSON.
    assert json.loads(instructions["HEALTHCHECK"].split("CMD ")[1])[0] == "python"
    command = json.loads(instructions["CMD"])
    assert command[:2] == ["uvicorn", "ev_tariff.serving.api:create_app"]
    assert command[-2:] == ["--port", "8000"]


# --- Continuous integration -----------------------------------------------------------------


@pytest.fixture(scope="module")
def workflow() -> dict[object, dict]:
    return yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))


def test_ci_runs_for_both_branches(workflow: dict[object, dict]) -> None:
    triggers = workflow[True]  # YAML reads the key `on` as true
    for event in ("push", "pull_request"):
        assert set(triggers[event]["branches"]) == {"master", "feat/remastered"}


def test_ci_runs_every_check(workflow: dict[object, dict]) -> None:
    steps = workflow["jobs"]["checks"]["steps"]
    commands = "\n".join(step.get("run", "") for step in steps)
    for command in (
        "uv sync --locked",
        "ruff check src tests scripts",
        "ruff format --check src tests scripts",
        "mypy src",
        "pytest",
    ):
        assert command in commands


def test_ci_starts_the_image_and_publishes_nothing(workflow: dict[object, dict]) -> None:
    job = workflow["jobs"]["docker-smoke"]
    assert job["needs"] == "checks" and job["runs-on"] == "ubuntu-latest"
    steps = [step.get("run", "") for step in job["steps"]]
    position = [
        next(number for number, text in enumerate(steps) if command in text)
        for command in (
            "docker build",
            "docker run --detach",
            'code /health)" = 200',
            "docker stop",
        )
    ]
    assert position == sorted(position)
    commands = "\n".join(steps)
    for unwanted in ("--volume", "--mount", " -v ", "docker push", "docker login"):
        assert unwanted not in commands


def test_ci_pins_actions_and_can_only_read(workflow: dict[object, dict]) -> None:
    used = [
        step["uses"] for job in workflow["jobs"].values() for step in job["steps"] if "uses" in step
    ]
    assert used and all(re.fullmatch(r"[\w./-]+@[0-9a-f]{40}", name) for name in used)
    assert workflow["permissions"] == {"contents": "read"}


def test_ci_and_image_use_the_locked_uv(workflow: dict[object, dict]) -> None:
    lock = (ROOT / "uv.lock").read_text(encoding="utf-8")
    locked = re.search(r'name = "uv"\nversion = "([^"]+)"', lock)
    assert locked is not None
    versions = [
        step["with"]["version"]
        for step in workflow["jobs"]["checks"]["steps"]
        if "setup-uv" in step.get("uses", "")
    ]
    assert versions == [locked[1]]
    assert f"uv=={locked[1]}" in (ROOT / "Dockerfile").read_text(encoding="utf-8")
