"""The generated parts of the README, written from one saved run.

Each part sits between two markers and is replaced as a whole. The text around them holds no
results, so the README can only say what the saved reports say.
"""

from collections.abc import Sequence
from pathlib import Path

from ev_tariff.artifacts import Run
from ev_tariff.reporting.results import (
    NAME,
    Results,
    assumptions,
    change,
    compared_tariffs,
    gain,
    response_table,
    response_text,
    signed,
    stress_table,
    stress_text,
    tiles,
    where_the_gain_comes_from,
)
from ev_tariff.simulation.benchmark import FLAT, HISTORICAL, POINT, STOCHASTIC, TIME_OF_USE

SIMPLE_FORECASTS = {
    "lag 168 h": "Same hour last week",
    "lag 24 h": "Same hour yesterday",
    "7-day same-hour mean": "Same hour, mean of 7 days",
    "recency-weighted same-hour mean": "Same hour, recent days weigh more",
}
MODELS = {"LightGBM, residual": "LightGBM, correcting that mean"}
COST_SCENARIOS = {
    "base": "As assumed",
    "flat": "Energy costs the same all day",
    "spiked": "Larger gap between night and peak costs",
}


def _table(head: Sequence[str], rows: Sequence[Sequence[str]], align: str) -> str:
    """`align` has one letter per column: l for text, r for numbers."""
    rule = [{"l": "---", "r": "---:"}[letter] for letter in align]
    if any(len(cells) != len(rule) for cells in (head, *rows)):
        raise ValueError("Every row needs one cell per column")
    return "\n".join("| " + " | ".join(cells) + " |" for cells in (head, rule, *rows))


def headline(results: Results) -> str:
    rows = [[label, f"**{value}**", note] for label, value, note in tiles(results)]
    return _table([f"Test days {results.days}", "Result", "Detail"], rows, "lrl")


def _tariffs(results: Results) -> list[str]:
    before = results.benchmark["policies"][HISTORICAL]
    rows = []
    for one in compared_tariffs(results):
        scores = one.scores
        broken = one.breaks_rules and one.name != NAME[HISTORICAL]
        rows.append(
            [
                f"**{one.name}**" if one.used else one.name + ", breaks a price rule" * broken,
                f"{scores['operating_value_cny'] / 1e3:,.0f}",
                signed(change(scores["operating_value_cny"], before["operating_value_cny"])),
                f"{scores['average_price_paid']:.3f}",
                f"{scores['zone_peaks_kw'] / 1e3:.1f}",
                f"{scores['overload_kwh'] / 1e3:.0f}",
            ]
        )
    head = [
        "Tariff",
        "Operating value, thousand CNY",
        "Against historical",
        "Price paid, CNY/kWh",
        "Zone peaks, MW",
        "Above limit, MWh",
    ]
    return [
        "### The tariffs compared",
        "Sorted by what customers pay. This is the central case, in which every zone reacts in the"
        " middle of the assumed range. The headline above averages"
        f" {results.benchmark['random_worlds']['worlds']} worlds with random reactions.",
        _table(head, rows, "lrrrrr"),
        f"**Where the gain comes from.** {where_the_gain_comes_from(results)}",
    ]


def _wrong_assumptions(results: Results) -> list[str]:
    head, rows = stress_table(results, (STOCHASTIC, POINT, FLAT, TIME_OF_USE))
    shown = (STOCHASTIC, FLAT, TIME_OF_USE)
    costs, limits = results.benchmark["cost_scenarios"], results.benchmark["grid_limits"]
    assumed = float(results.benchmark["assumed"]["limits"]["grid_share_of_peak"])
    cases = [(label, costs[name]) for name, label in COST_SCENARIOS.items()]
    cases += [
        (f"Grid limit at {share} x the past peak instead of {assumed}", limits[share])
        for share in sorted(limits, key=float)
        if float(share) != assumed
    ]
    return [
        "### If the assumptions are wrong",
        f"{stress_text(results)} All values are operating value against the historical tariff.",
        _table(["True elasticity", *head[1:]], rows, "l" + "r" * len(rows[0][1:])),
        "Other costs and limits, which the optimizer is told about:",
        _table(
            ["Assumption", *(NAME[policy] for policy in shown)],
            [[label, *(signed(gain(row, policy)) for policy in shown)] for label, row in cases],
            "lrrr",
        ),
    ]


def _forecast(results: Results) -> list[str]:
    report, winner = results.forecast, results.forecast["winner"]
    scores, hidden = report["holdout"]["scores"], report["holdout"]["unseen_zones"]
    count = report["hidden_zones"]

    def row(label: str, name: str, in_hidden: str) -> list[str]:
        return [
            label,
            f"{100 * scores[name]['wape']:.2f}%",
            f"{scores[name]['rmse']:.1f}",
            f"{100 * hidden[in_hidden]['wape']:.2f}%",
        ]

    rows = [row(label, name, name) for name, label in SIMPLE_FORECASTS.items()]
    used = f"**{MODELS.get(winner, winner)} (used)**"
    rows.append(row(used, winner, "model that never saw these zones"))
    covered = report["holdout"]["intervals"]
    return [
        "### Demand forecast",
        _table(["Forecast", "WAPE", "RMSE, kWh", f"WAPE in {count} hidden zones"], rows, "lrrr"),
        "WAPE is the sum of all errors divided by total demand. For the last column, a second copy"
        f" of the model was trained without {count} of the {results.benchmark['zones']} zones, to"
        " see how it does in a new place. The 80% interval covered"
        f" {100 * covered['calibrated']['coverage']:.1f}% of the hours,"
        f" {100 * covered['raw']['coverage']:.1f}% before calibration.",
    ]


def results_section(results: Results) -> str:
    manifest = results.manifest
    head, rows = response_table(results)
    return "\n\n".join(
        [
            f"Run `{manifest['run_id']}`, code version `{manifest['git_sha'][:12]}`.",
            *_tariffs(results),
            *_wrong_assumptions(results),
            *_forecast(results),
            "### Price response",
            response_text(results),
            _table(head, rows, "lrr"),
        ]
    )


def settings(results: Results) -> str:
    """The symbols of the optimization problem with their values."""
    assumed = dict(assumptions(results))
    optimizer = results.manifest["config"]["pricing"]["optimizer"]
    first, last = (results.benchmark["tuning"]["days"][index] for index in (0, -1))
    overload = float(results.benchmark["assumed"]["costs"]["overload_per_kwh"])
    chosen = f"chosen on {first} to {last}"
    rows = [
        ["$c_t$", "Energy cost", assumed["Energy cost"], "assumed"],
        ["$\\lambda_{peak}$", "Peak charge", assumed["Peak charge"], "assumed"],
        ["$\\lambda_{over}$", "Price of overload", assumed["Overload"], "assumed"],
        ["$C_z$", "Local limit", assumed["Local limit"], "assumed"],
        ["$b, g$", "Price response", assumed["Price response"], "assumed"],
        [
            "$\\lambda_{tail}$",
            "Extra price of overload in the worst scenarios",
            f"{optimizer['risk_weight'] * overload:g} CNY per kWh",
            chosen,
        ],
        [
            "$\\lambda_{ramp}$",
            "Penalty on price steps",
            str(optimizer["smoothness"]),
            chosen,
        ],
        ["$M$", "Scenarios", str(optimizer["scenario_count"]), "fixed"],
        ["$\\alpha$", "CVaR level", str(optimizer["cvar_level"]), "fixed"],
    ]
    return _table(["Symbol", "Meaning", "Value", "Origin"], rows, "llll")


def data(results: Results) -> str:
    report = results.quality
    dataset, panel, units = report["dataset"], report["panel"], report["units"]
    low, high = units["price"]["range"]
    minutes = results.manifest["config"]["data"]["raw_interval_minutes"]
    facts = [
        ["Period", f"{dataset['first'][:10]} to {dataset['last'][:10]}, every {minutes} minutes"],
        ["Time zone", dataset["timezone"]],
        ["Zones", str(dataset["zones"])],
        ["Public charging piles", f"{dataset['piles']:,}"],
        ["Time stamps", f"{dataset['timestamps']:,}"],
        ["Hourly table", f"{panel['rows']:,} rows, {panel['missing_values']} missing values"],
        [
            "Posted prices",
            f"{low:.2f} to {high:.2f} CNY per kWh, changing over time in"
            f" {report['zones']['price_varies']} zones",
        ],
    ]
    files = [
        [
            f"`{name}.csv`",
            found["unit"],
            found.get("hourly_rule", "one fixed value"),
            found["evidence"],
        ]
        for name, found in units.items()
        if isinstance(found, dict) and "unit" in found
    ]
    return "\n\n".join(
        [
            _table([dataset["name"], ""], facts, "ll"),
            _table(["File", "Unit", "Turned into hours by", "Check"], files, "llll"),
        ]
    )


PARTS = {"headline": headline, "results": results_section, "settings": settings, "data": data}


def with_generated_parts(text: str, results: Results) -> str:
    """Replace every generated part. Fails unless each pair of markers is there exactly once."""
    for name, write in PARTS.items():
        start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
        if text.count(start) != 1 or text.count(end) != 1 or text.index(start) > text.index(end):
            raise ValueError(f"The README needs {start} and {end} exactly once, in this order")
        before, after = text.split(start)[0], text.split(end)[1]
        text = f"{before}{start}\n\n{write(results)}\n\n{end}{after}"
    return text


def write_readme(run: Run, path: Path) -> Path:
    text = with_generated_parts(path.read_text(encoding="utf-8"), Results.load(run))
    path.write_text(text, encoding="utf-8", newline="\n")
    return path
