"""The README may only say what the saved reports say."""

import re
from pathlib import Path

import pytest

from ev_tariff.artifacts import (
    BENCHMARK_REPORT,
    FORECAST_REPORT,
    LATEST_FILE,
    QUALITY_REPORT,
    load_run,
    read_json,
)
from ev_tariff.config import Config, load_config
from ev_tariff.pipeline import run_readme
from ev_tariff.reporting.readme_tables import PARTS, with_generated_parts
from ev_tariff.reporting.results import NAME, WITHOUT_CAP, Results, clock, gain_by_source
from ev_tariff.simulation.benchmark import FLAT, HISTORICAL, STOCHASTIC

ROOT = Path(__file__).parents[1]
README = ROOT / "readme.md"


def part(text: str, name: str) -> str:
    return text.split(f"<!-- {name}:start -->")[1].split(f"<!-- {name}:end -->")[0].strip()


def hand_written(text: str) -> str:
    """The text without generated parts, code and formulas."""
    for name in PARTS:
        text = text.replace(part(text, name), "")
    text = re.sub(r"^```.*?^```", "", text, flags=re.DOTALL | re.MULTILINE)
    return re.sub(r"`[^`\n]+`", "", text)


def rows(table: str) -> dict[str, list[str]]:
    """Cells of every table row, by the first cell without its bold marks."""
    found = [line.strip("| ").split(" | ") for line in table.splitlines() if line.startswith("|")]
    return {cells[0].replace("**", ""): cells[1:] for cells in found}


@pytest.fixture(scope="module")
def results(finished: Config) -> Results:
    return Results.load(load_run(finished.paths.artifacts_dir))


@pytest.fixture(scope="module")
def text() -> str:
    return README.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def written(finished: Config, text: str, tmp_path_factory: pytest.TempPathFactory) -> str:
    """The README with the numbers of the synthetic city."""
    copy = tmp_path_factory.mktemp("readme") / "readme.md"
    copy.write_text(text, encoding="utf-8")
    run_readme(finished, copy)
    return copy.read_text(encoding="utf-8")


# --- Generated parts ------------------------------------------------------------------------


def test_only_the_generated_parts_change(written: str, text: str, results: Results) -> None:
    assert hand_written(written) == hand_written(text)
    for name, write in PARTS.items():
        assert part(written, name) == write(results) != part(text, name)
    assert with_generated_parts(written, results) == written, "writing twice changes nothing"


def test_numbers_equal_the_saved_reports(finished: Config, written: str) -> None:
    """Worked out here from the raw reports, independently of the reporting code."""
    folder = load_run(finished.paths.artifacts_dir).folder
    benchmark, forecast, quality = (
        read_json(folder / name) for name in (BENCHMARK_REPORT, FORECAST_REPORT, QUALITY_REPORT)
    )
    table = rows(part(written, "results"))
    policies = benchmark["policies"]
    before, after = policies[HISTORICAL], policies[STOCHASTIC]
    value = after["operating_value_cny"]
    assert table["Risk-aware optimizer (used)"] == [
        f"{value / 1000:,.0f}",
        f"{(value / before['operating_value_cny'] - 1) * 100:+.1f}%",
        f"{after['average_price_paid']:.3f}",
        f"{after['zone_peaks_kw'] / 1000:.1f}",
        f"{after['overload_kwh'] / 1000:.0f}",
    ]
    marked = {name for name in table if name.endswith(", breaks a price rule")}
    broken = {NAME[name] for name, row in policies.items() if row["rule_violations"]}
    assert marked == {f"{name}, breaks a price rule" for name in broken | {WITHOUT_CAP}}
    no_cap = benchmark["fairness"]["none"]["operating_value_cny"]
    assert table["Optimizer without the average cap, breaks a price rule"][0] == (
        f"{no_cap / 1000:,.0f}"
    )

    def gains(row: dict[str, dict[str, float]], *names: str) -> list[str]:
        old = row[HISTORICAL]["operating_value_cny"]
        return [f"{(row[name]['operating_value_cny'] / old - 1) * 100:+.1f}%" for name in names]

    strongest = benchmark["stress_own_elasticity"]["-1.0"]
    assert table["-1.0"][0] == gains(strongest, STOCHASTIC)[0]
    assert table["-1.0"][2] == gains(strongest, FLAT)[0]
    flat_costs = benchmark["cost_scenarios"]["flat"]
    assert table["Energy costs the same all day"][:2] == gains(flat_costs, STOCHASTIC, FLAT)
    wider = benchmark["grid_limits"]["1.0"]
    label = "Grid limit at 1.0 x the past peak instead of 0.9"
    assert table[label][:2] == gains(wider, STOCHASTIC, FLAT)

    yesterday = forecast["holdout"]["scores"]["lag 24 h"]
    assert table["Same hour yesterday"][:2] == [
        f"{yesterday['wape'] * 100:.2f}%",
        f"{yesterday['rmse']:.1f}",
    ]
    facts = rows(part(written, "data"))
    assert facts["Public charging piles"] == [f"{quality['dataset']['piles']:,}"]
    assert facts["Hourly table"] == [f"{quality['panel']['rows']:,} rows, 0 missing values"]


def test_the_gain_is_split_without_a_remainder(results: Results) -> None:
    policies = results.benchmark["policies"]
    total = (
        policies[STOCHASTIC]["operating_value_cny"] - policies[HISTORICAL]["operating_value_cny"]
    )
    assert sum(gain_by_source(results).values()) == pytest.approx(total, rel=1e-9)


def test_hours_are_shown_in_unbroken_blocks() -> None:
    assert clock(range(8)) == "00:00 to 08:00"
    assert clock([10, 11, 14, 15, 16, 17, 18]) == "10:00 to 12:00 and 14:00 to 19:00"
    assert clock([23]) == "23:00 to 24:00"


def test_wrong_markers_are_refused(text: str, results: Results) -> None:
    start, end = "<!-- data:start -->", "<!-- data:end -->"
    swapped = text.replace(start, "x").replace(end, start).replace("x", end, 1)
    for broken in (text.replace(start, ""), text.replace(end, end + end), swapped):
        with pytest.raises(ValueError, match="exactly once"):
            with_generated_parts(broken, results)


@pytest.mark.realdata
def test_the_readme_shows_the_latest_run(text: str) -> None:
    artifacts = load_config().paths.artifacts_dir
    if not (artifacts / LATEST_FILE).is_file():
        pytest.skip("no saved run here")
    assert with_generated_parts(text, Results.load(load_run(artifacts))) == text


# --- Hand-written text ----------------------------------------------------------------------


def test_hand_written_text_holds_no_results(text: str) -> None:
    """Finding B9. Figures from other studies are allowed only as the text of a link to them."""
    plain = re.sub(r"\[[^\]]*\]\([^)]*\)", "", hand_written(text)).replace("Python 3.12", "")
    assert re.findall(r"\d[.,]\d+|\d+ ?%", plain) == []
    assert not re.search(r"R²|R\^2|multi-agent|reinforcement", plain, re.IGNORECASE)


def test_tables_have_one_cell_per_column(text: str, written: str) -> None:
    for page in (text, written):
        tables = re.findall(r"(?:^\|.*\|$\n?)+", page, flags=re.MULTILINE)
        assert len(tables) >= 12
        for table in tables:
            lines = table.strip().splitlines()
            assert len({line.count("|") for line in lines}) == 1, lines[0]
            assert set(lines[1]) <= set("|-: "), lines[0]


def test_links_files_and_options_exist(text: str) -> None:
    links = re.findall(r"\]\(([^)]+)\)", text)
    local = [link for link in links if not link.startswith(("http", "#"))]
    assert local and all((ROOT / link).exists() for link in local)
    headings = {re.sub(r"[^a-z ]", "", line.lower()).strip() for line in text.splitlines()}
    assert all(link[1:].replace("-", " ") in headings for link in links if link[0] == "#")

    named = set(re.findall(r"`(test_\w+\.py)`", text))
    assert named and all((ROOT / "tests" / name).is_file() for name in named)
    steps = text.split("| Step | Code")[1].split("\n\n")[0]
    code = re.findall(r"`([\w/.]+)`", steps.split("\n", 1)[1])
    assert code and all((ROOT / "src/ev_tariff" / name).exists() for name in code)

    for script, options in re.findall(r"scripts\\(\w+\.py)([^\n#]*)", text):
        source = (ROOT / "scripts" / script).read_text(encoding="utf-8")
        assert all(f'"{option}"' in source for option in re.findall(r"--[\w-]+", options))
