import json
import re
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ev_tariff.artifacts import (
    BENCHMARK_REPORT,
    DASHBOARD_FILE,
    ELASTICITY_REPORT,
    FORECAST_REPORT,
    load_run,
    read_json,
)
from ev_tariff.config import Config
from ev_tariff.pipeline import run_dashboard
from ev_tariff.reporting.dashboard import TEMPLATE, render
from ev_tariff.reporting.results import Results, tiles
from ev_tariff.simulation.benchmark import HISTORICAL, STOCHASTIC


class Page(HTMLParser):
    """Visible text, element ids and links of a page."""

    def __init__(self, text: str) -> None:
        super().__init__()
        self.words: list[str] = []
        self.ids: list[str] = []
        self.links: list[str] = []
        self._hidden = 0
        self.feed(text)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._hidden += tag in ("script", "style")
        for name, value in attrs:
            if name == "id":
                self.ids.append(value or "")
            if name in ("src", "href"):
                self.links.append(value or "")

    def handle_endtag(self, tag: str) -> None:
        self._hidden -= tag in ("script", "style")

    def handle_data(self, data: str) -> None:
        if not self._hidden and data.strip():
            self.words.append(" ".join(data.split()))

    @property
    def text(self) -> str:
        return " ".join(self.words)


@pytest.fixture(scope="module")
def results(finished: Config) -> Results:
    return Results.load(load_run(finished.paths.artifacts_dir))


@pytest.fixture(scope="module")
def html(finished: Config) -> str:
    path = Path(run_dashboard(finished)["path"])
    assert path == finished.paths.artifacts_dir / DASHBOARD_FILE
    return path.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def page(html: str) -> Page:
    return Page(html)


def embedded(html: str, name: str) -> Any:
    """A JSON constant from the page's script."""
    start = html.rindex(f"const {name} = ") + len(f"const {name} = ")
    return json.JSONDecoder().raw_decode(html[start:])[0]


def test_the_page_works_without_a_network(page: Page, html: str) -> None:
    assert page.links == []
    assert "$" not in page.text, "every placeholder is filled"
    assert re.search(r"@import|url\(", html[: html.index("<body>")]) is None


def test_every_chart_has_a_table(page: Page, html: str) -> None:
    figures = embedded(html, "figures")
    assert list(figures) == ["hourly", "heatmap", "pareto", "stress", "elasticity", "zone"]
    for name in figures:
        assert page.ids.count(name) == 1 and page.ids.count(f"{name}-table") == 1


# --- Finding B9: no typed-in results --------------------------------------------------------


def test_the_template_contains_no_numbers() -> None:
    assert re.findall(r"\d", Page(TEMPLATE.read_text(encoding="utf-8")).text) == []


def test_headline_numbers_equal_the_saved_reports(finished: Config, page: Page) -> None:
    """Worked out here from the raw reports, independently of the dashboard code."""
    folder = load_run(finished.paths.artifacts_dir).folder
    benchmark, forecast = (read_json(folder / name) for name in (BENCHMARK_REPORT, FORECAST_REPORT))
    before, after = (benchmark["policies"][name] for name in (HISTORICAL, STOCHASTIC))
    gain = benchmark["random_worlds"]["policies"][STOCHASTIC]["gain_pct"]
    against_old = gain["operating_value_vs_historical_actual"]
    paid = 100 * (after["average_price_paid"] / before["average_price_paid"] - 1)
    bill = benchmark["fairness"]["average and bill"]["operating_value_cny"]
    wape = forecast["holdout"]["scores"][forecast["winner"]]["wape"]
    strong = benchmark["stress_own_elasticity"]["-1.0"]
    strong_gain = strong[STOCHASTIC]["operating_value_cny"] / before["operating_value_cny"] - 1
    strict = read_json(folder / ELASTICITY_REPORT)["specifications"]["E1-strict"]
    for expected in (
        f"{against_old['mean']:+.0f}%",
        f"{against_old['low']:+.0f}% to {against_old['high']:+.0f}% in 10 simulated worlds",
        f"{paid:+.1f}%",
        f"{100 * (bill / before['operating_value_cny'] - 1):+.1f}%",
        f"{100 * strong_gain:+.1f}% at an elasticity of -1.0",
        f"{before['overload_kwh'] / 1e3:.0f} to {after['overload_kwh'] / 1e3:.0f} MWh",
        f"{100 * wape:.1f}%",
        f"It gives {strict['coefficients']['log_price']['estimate']:.2f} with",
    ):
        assert expected in page.text


def scaled(value: Any, factor: float) -> Any:
    if isinstance(value, dict):
        return {key: scaled(item, factor) for key, item in value.items()}
    if isinstance(value, list):
        return [scaled(item, factor) for item in value]
    return value * factor if isinstance(value, float) else value


def test_every_headline_number_moves_with_the_reports(results: Results) -> None:
    changed = Results(**vars(results) | {"benchmark": json.loads(json.dumps(results.benchmark))})
    for name in ("random_worlds", "fairness"):
        changed.benchmark[name] = scaled(changed.benchmark[name], 1.7)
    changed.benchmark["policies"][STOCHASTIC] = scaled(results.benchmark["policies"][STOCHASTIC], 3)
    for row in changed.benchmark["stress_own_elasticity"].values():
        row[STOCHASTIC] = scaled(row[STOCHASTIC], 3)
    forecast = scaled(results.forecast, 1.7)
    changed = Results(**vars(changed) | {"forecast": forecast})
    for (label, old, _), (_, new, _) in zip(tiles(results), tiles(changed), strict=True):
        assert old != new, label


def test_the_gain_is_shown_with_what_it_costs(results: Results) -> None:
    """The first four numbers belong together: the gain, its price, and when it disappears."""
    benchmark = json.loads(json.dumps(results.benchmark))
    stress = benchmark["stress_own_elasticity"]
    stress["-1.0"][STOCHASTIC]["operating_value_cny"] = 110.0
    stress["-1.0"][HISTORICAL]["operating_value_cny"] = 100.0
    stress["-1.5"] = json.loads(json.dumps(stress["-1.0"]))
    stress["-1.5"][STOCHASTIC]["operating_value_cny"] = 75.0
    changed = Results(**vars(results) | {"benchmark": benchmark})
    first = tiles(changed)[:4]
    assert [label for label, _, _ in first] == [
        "Operating value against the historical tariff",
        "What customers pay per kWh",
        "Operating value if the usual bill may not rise",
        "Operating value if drivers react more strongly",
    ]
    assert first[3][1:] == ("-25.0%", "at an elasticity of -1.5, +10.0% at -1.0")

    benchmark["assumed"]["demand_response"]["own"] = [-1.5, -0.2]  # nothing stronger was tested
    assert first[3][0] not in {label for label, _, _ in tiles(changed)}


def test_charts_hold_the_saved_numbers(results: Results, html: str) -> None:
    figures, zones = embedded(html, "figures"), embedded(html, "zones")
    stress = {trace["name"]: trace for trace in figures["stress"]["data"]}
    row = results.benchmark["stress_own_elasticity"]["-1.0"]
    gain = row[STOCHASTIC]["operating_value_cny"] / row[HISTORICAL]["operating_value_cny"] - 1
    trace = stress["Risk-aware optimizer (used)"]
    assert trace["x"] == [-1.0, 0.0]
    assert trace["y"][0] == pytest.approx(100 * gain, abs=0.006)

    heat = figures["heatmap"]["data"][0]
    prices = results.matrix(STOCHASTIC, "price") - results.matrix(HISTORICAL, "price")
    by_hour = prices.groupby(prices.index.hour).mean()
    for column, line in zip(heat["customdata"], heat["z"], strict=True):
        np.testing.assert_allclose(line, by_hour[int(column[0][2])], atol=6e-4)

    for zone, series in zones.items():
        real = results.matrix(HISTORICAL, "demand_kwh")[int(zone)]
        np.testing.assert_allclose(series["actual"], real, atol=0.051)
        assert len({len(values) for values in series.values()}) == 1


def test_a_script_cannot_be_broken_out_of(results: Results) -> None:
    manifest = results.manifest | {"run_id": "</script><b>x</b>"}
    text = render(Results(**vars(results) | {"manifest": manifest}))
    assert "</script><b>x" not in text and "&lt;/script&gt;" in text


@pytest.mark.parametrize("source", ["measured", "assumed_band"])
def test_the_elasticity_text_follows_the_decision(results: Results, source: str) -> None:
    decision = results.elasticity["decision"] | {"source": source}
    report = results.elasticity | {"decision": decision}
    text = Page(render(Results(**vars(results) | {"elasticity": report}))).text
    assert ("It is an assumption, not a measurement" in text) == (source == "assumed_band")


def test_tariff_columns_used_by_the_page_exist(results: Results) -> None:
    needed = {"timestamp", "zone_id", "policy", "price", "demand_kwh", "limit_kw"}
    assert needed == set(results.tariffs.columns)
    assert len(results.predictions) > 0
