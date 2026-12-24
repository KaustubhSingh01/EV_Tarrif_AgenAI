"""One self-contained HTML page with the saved results of one run.

Nothing is modelled here. Every number on the page, including those in the text, is read from the
files of the run, so the page can never disagree with them.
"""

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from html import escape
from pathlib import Path
from string import Template
from typing import Any, Self

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

from ev_tariff.artifacts import (
    BENCHMARK_REPORT,
    ELASTICITY_REPORT,
    FORECAST_REPORT,
    PREDICTIONS_FILE,
    TARIFFS_FILE,
    Run,
    read_json,
)
from ev_tariff.data.panel import FloatArray
from ev_tariff.simulation.benchmark import (
    AT_CAP,
    FLAT,
    HISTORICAL,
    ORACLE,
    POINT,
    STOCHASTIC,
    TIME_OF_USE,
)

TEMPLATE = Path(__file__).with_name("dashboard.html")
ZONES_IN_DETAIL = 12

SURFACE, INK, MUTED = "#191919", "#efefef", "#9c9c9c"
GRID, AXIS, NEUTRAL = "#303030", "#474747", "#383838"
CHEAPER, DEARER = "#338ced", "#eb6263"
COLOR = {
    STOCHASTIC: "#338ced",
    POINT: "#e76624",
    FLAT: "#00a888",
    HISTORICAL: MUTED,
}
NAME = {
    HISTORICAL: "Historical tariff",
    FLAT: "Flat, same daily average",
    AT_CAP: "Flat at the highest price",
    TIME_OF_USE: "Time of use",
    POINT: "Optimizer, single forecast",
    STOCHASTIC: "Risk-aware optimizer (used)",
    ORACLE: "Perfect foresight",
}
SPECIFICATIONS = {
    "E1-strict": "Across days (decides)",
    "E1-strict Poisson, robustness only": "Across days, Poisson",
    "E1 log-log, demand + 1": "Across hours",
    "E1 Poisson (PPML)": "Across hours, Poisson",
}


@dataclass(frozen=True)
class Results:
    manifest: dict[str, Any]
    benchmark: dict[str, Any]
    forecast: dict[str, Any]
    elasticity: dict[str, Any]
    tariffs: pd.DataFrame
    predictions: pd.DataFrame

    @classmethod
    def load(cls, run: Run) -> Self:
        predictions = pd.read_parquet(run.folder / PREDICTIONS_FILE)
        return cls(
            manifest=run.manifest,
            benchmark=read_json(run.folder / BENCHMARK_REPORT),
            forecast=read_json(run.folder / FORECAST_REPORT),
            elasticity=read_json(run.folder / ELASTICITY_REPORT),
            tariffs=pd.read_parquet(run.folder / TARIFFS_FILE),
            predictions=predictions[predictions["block"] == "holdout"],
        )

    def matrix(self, policy: str, column: str) -> pd.DataFrame:
        """Hours by zones."""
        rows = self.tariffs[self.tariffs["policy"] == policy]
        return rows.pivot(index="timestamp", columns="zone_id", values=column)


@dataclass(frozen=True)
class Card:
    """A chart with its explanation and the same numbers as a table."""

    key: str
    title: str
    text: str
    figure: go.Figure
    head: Sequence[str]
    rows: Sequence[Sequence[Any]]


def _rounded(values: Iterable[float], digits: int = 4) -> list[float]:
    return [round(float(value), digits) for value in values]


def _signed(value: float, digits: int = 1) -> str:
    return f"{value:+.{digits}f}%"


def _change(new: float, old: float) -> float:
    return 100 * (new / old - 1)


def _clock(hours: Sequence[int]) -> str:
    return f"{min(hours):02d}:00 to {max(hours) + 1:02d}:00"


def _axis(title: str, **options: Any) -> dict[str, Any]:
    return {
        "title": {"text": title, "font": {"color": MUTED, "size": 12}},
        "gridcolor": GRID,
        "linecolor": AXIS,
        "zeroline": False,
        "tickfont": {"color": MUTED},
        **options,
    }


def _figure(traces: Sequence[Any], height: int, **layout: Any) -> go.Figure:
    figure = go.Figure(data=list(traces))
    figure.update_layout(
        height=height,
        margin={"l": 64, "r": 24, "t": 16, "b": 48},
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font={"family": 'system-ui, -apple-system, "Segoe UI", sans-serif', "color": INK},
        hoverlabel={"bgcolor": "#242424", "bordercolor": AXIS, "font": {"color": INK}},
        legend={
            "orientation": "h",
            "y": 1.0,
            "yanchor": "bottom",
            "x": 0,
            "font": {"color": INK},
            "traceorder": "normal",
        },
        **layout,
    )
    return figure


def _line(
    x: Sequence[Any], y: Sequence[float], name: str, color: str, **options: Any
) -> go.Scatter:
    return go.Scatter(
        x=x, y=y, name=name, mode="lines", line={"color": color, "width": 2}, **options
    )


# --- Charts ---------------------------------------------------------------------------------


def hourly_card(results: Results) -> Card:
    hourly = results.benchmark["hourly"]
    before, after = hourly[HISTORICAL], hourly[STOCHASTIC]
    night = results.benchmark["assumed"]["costs"]["valley_hours"]
    day = [hour for hour in range(24) if hour not in night]

    def paid(profile: dict[str, list[float]], hours: list[int]) -> float:
        load, price = np.array(profile["load_kw"])[hours], np.array(profile["price_paid"])[hours]
        return float((load * price).sum() / load.sum())

    load = np.array(before["load_kw"])
    traces = []
    for row, (key, scale) in enumerate((("price_paid", 1.0), ("load_kw", 1e-3)), start=1):
        for policy, profile in ((HISTORICAL, before), (STOCHASTIC, after)):
            values = _rounded(np.array(profile[key]) * scale)
            traces.append(
                _line(
                    list(range(24)),
                    values,
                    NAME[policy],
                    COLOR[policy],
                    yaxis="y" if row == 1 else "y2",
                    showlegend=row == 1,
                    hovertemplate="%{y:.2f} CNY/kWh" if row == 1 else "%{y:.1f} MW",
                )
            )
    figure = _figure(
        traces,
        480,
        hovermode="x unified",
        xaxis=_axis("Hour of the day", tickmode="linear", dtick=2, anchor="y2", showgrid=False),
        yaxis=_axis("Price paid, CNY/kWh", domain=[0.56, 1.0], rangemode="tozero"),
        yaxis2=_axis("City load, MW", domain=[0.0, 0.44], rangemode="tozero"),
    )
    text = (
        f"{100 * load[night].sum() / load.sum():.0f}% of the energy is sold from {_clock(night)}."
        f" There the optimizer changes the price paid from {paid(before, night):.2f} to"
        f" {paid(after, night):.2f} CNY/kWh. In the other hours it goes from"
        f" {paid(before, day):.2f} to {paid(after, day):.2f}. The rule caps the plain average of"
        " the 24 hourly prices, so a dearer hour with many customers can be offset by a cheaper"
        " hour with few."
    )
    rows = [
        [
            f"{hour:02d}:00",
            f"{before['price_paid'][hour]:.3f}",
            f"{after['price_paid'][hour]:.3f}",
            f"{before['load_kw'][hour] / 1e3:.1f}",
            f"{after['load_kw'][hour] / 1e3:.1f}",
        ]
        for hour in range(24)
    ]
    head = ["Hour", "Paid, historical", "Paid, optimized", "MW, historical", "MW, optimized"]
    return Card("hourly", "Price and load by hour", text, figure, head, rows)


def heatmap_card(results: Results) -> Card:
    before, after = (results.matrix(policy, "price") for policy in (HISTORICAL, STOCHASTIC))
    energy = results.matrix(HISTORICAL, "demand_kwh").sum().sort_values()
    order = energy.index  # Plotly draws the first row at the bottom

    def by_hour(prices: pd.DataFrame) -> FloatArray:
        return prices.groupby(prices.index.hour).mean()[order].to_numpy().T

    old, new = by_hour(before), by_hour(after)
    change = new - old
    limit = float(np.quantile(np.abs(change), 0.98))
    figure = _figure(
        [
            go.Heatmap(
                z=np.round(change, 3).tolist(),
                x=list(range(24)),
                y=list(range(len(order))),
                customdata=np.stack(
                    [np.round(old, 3), np.round(new, 3), np.tile(order, (24, 1)).T], axis=-1
                ).tolist(),
                zmin=-limit,
                zmax=limit,
                colorscale=[[0, CHEAPER], [0.5, NEUTRAL], [1, DEARER]],
                colorbar={
                    "title": {"text": "CNY/kWh", "font": {"color": MUTED, "size": 12}},
                    "tickfont": {"color": MUTED},
                    "outlinewidth": 0,
                    "thickness": 12,
                },
                hovertemplate=(
                    "Zone %{customdata[2]:.0f}, %{x}:00<br>%{customdata[0]:.2f} to"
                    " %{customdata[1]:.2f} CNY/kWh<extra></extra>"
                ),
            )
        ],
        520,
        xaxis=_axis("Hour of the day", tickmode="linear", dtick=2, showgrid=False),
        yaxis=_axis("Zones, most energy at the top", showticklabels=False, showgrid=False),
    )
    share = [
        [f"{hour:02d}:00", f"{100 * (row > 0).mean():.0f}%", f"{row.mean():+.3f}"]
        for hour, row in enumerate(change.T)
    ]
    text = (
        f"Optimized minus historical price for all {len(order)} zones, averaged over the"
        f" {len(results.benchmark['days'])} days. Red hours got dearer, blue hours cheaper."
    )
    head = ["Hour", "Zones with a higher price", "Average change, CNY/kWh"]
    return Card("heatmap", "Price change by zone and hour", text, figure, head, share)


def pareto_card(results: Results) -> Card:
    policies, fairness = results.benchmark["policies"], results.benchmark["fairness"]
    points = [
        (NAME[name], row, bool(row["rule_violations"]), name == STOCHASTIC)
        for name, row in policies.items()
    ]
    points += [
        ("Optimizer without the average cap", fairness["none"], True, False),
        ("Optimizer, usual bill held constant", fairness["average and bill"], False, False),
    ]
    points.sort(key=lambda point: point[1]["average_price_paid"])
    place = {
        NAME[HISTORICAL]: "bottom right",
        "Optimizer, usual bill held constant": "top left",
        NAME[POINT]: "top left",
        NAME[AT_CAP]: "top left",
        "Optimizer without the average cap": "bottom left",
    }
    figure = _figure(
        [
            go.Scatter(
                x=[round(row["average_price_paid"], 4)],
                y=[round(row["operating_value_cny"] / 1e6, 3)],
                mode="markers+text",
                text=[name],
                textposition=place.get(name, "bottom right"),
                textfont={"color": INK if used else MUTED, "size": 12},
                marker={
                    "size": 13 if used else 10,
                    "color": SURFACE if breaks else (COLOR[STOCHASTIC] if used else MUTED),
                    "line": {"width": 2, "color": MUTED if breaks else SURFACE},
                },
                customdata=[[row["margin_cny"] / 1e6, row["overload_kwh"] / 1e3]],
                hovertemplate=(
                    f"{name}<br>%{{y:.2f}} million CNY operating value<br>%{{x:.3f}} CNY/kWh paid"
                    "<br>%{customdata[0]:.2f} million CNY margin"
                    "<br>%{customdata[1]:.0f} MWh above the limit<extra></extra>"
                ),
                showlegend=False,
                cliponaxis=False,
            )
            for name, row, breaks, used in points
        ],
        480,
        xaxis=_axis("Average price customers pay, CNY/kWh", range=_padded(points, 0.3)),
        yaxis=_axis("Operating value, million CNY", rangemode="tozero"),
    )
    text = (
        "Up is better for the operator, left is better for customers. Hollow points break the price"
        " rules and are shown only for reference. Operating value is margin minus peak charges and"
        " the cost of overloads."
    )
    rows = [
        [
            name,
            f"{row['operating_value_cny'] / 1e3:,.0f}",
            f"{row['margin_cny'] / 1e3:,.0f}",
            f"{row['average_price_paid']:.3f}",
            f"{row['zone_peaks_kw'] / 1e3:.1f}",
            f"{row['peak_to_average']:.3f}",
            f"{row['overload_kwh'] / 1e3:.1f}",
            "yes" if breaks else "no",
        ]
        for name, row, breaks, _ in points
    ]
    head = [
        "Tariff",
        "Operating value, thousand CNY",
        "Margin, thousand CNY",
        "Price paid, CNY/kWh",
        "Zone peaks, MW",
        "Peak to average",
        "Above limit, MWh",
        "Breaks a price rule",
    ]
    return Card("pareto", "Operator value and what customers pay", text, figure, head, rows)


def _padded(points: Sequence[tuple[str, dict[str, Any], bool, bool]], share: float) -> list[float]:
    """Axis range with room for the labels beside the outermost points."""
    prices = [row["average_price_paid"] for _, row, _, _ in points]
    room = share * (max(prices) - min(prices))
    return [min(prices) - room, max(prices) + room / 4]


def stress_card(results: Results) -> Card:
    stress = results.benchmark["stress_own_elasticity"]
    levels = sorted(stress, key=float)
    drawn = (STOCHASTIC, POINT, FLAT)  # more crossing lines could not be told apart by color
    shown = (*drawn, TIME_OF_USE, ORACLE)
    worst = levels[0]

    def gain(level: str, policy: str) -> float:
        row = stress[level]
        value = row[policy]["operating_value_cny"]
        return _change(value, row[HISTORICAL]["operating_value_cny"])

    figure = _figure(
        [
            _line(
                [float(level) for level in levels],
                _rounded([gain(level, policy) for level in levels], 2),
                NAME[policy],
                COLOR[policy],
                hovertemplate="%{y:+.1f}%",
            )
            for policy in drawn
        ],
        440,
        hovermode="x unified",
        xaxis=_axis(
            "Own-price elasticity of the simulated drivers",
            showgrid=False,
            range=[1.25 * float(worst), 0.03],  # room for the names at the left end
            tickvals=[float(level) for level in levels],
        ),
        yaxis=_axis("Operating value against the historical tariff", ticksuffix="%"),
        shapes=[_reference_line("y", 0) | {"xref": "x", "x0": float(worst), "x1": 0}],
        annotations=[
            _reference_name("Historical tariff", y=0),
            *(
                {
                    "text": NAME[policy],
                    "x": float(worst),
                    "y": gain(worst, policy),
                    "xanchor": "right",
                    "xshift": -8,
                    "showarrow": False,
                    "font": {"color": INK, "size": 12},
                }
                for policy in drawn
            ),
        ],
    )
    text = (
        "Each tariff was set without knowing how drivers would react. Here the simulated drivers"
        f" react more strongly (left) or hardly at all (right). At {worst} the risk-aware tariff"
        f" ends {_signed(gain(worst, STOCHASTIC))} against the historical one, the single-forecast"
        f" tariff {_signed(gain(worst, POINT))}."
    )
    rows = [[level, *(_signed(gain(level, policy)) for policy in shown)] for level in levels]
    head = ["Elasticity", *(NAME[policy] for policy in shown)]
    return Card("stress", "If drivers react differently than assumed", text, figure, head, rows)


def _reference_line(axis: str, value: float) -> dict[str, Any]:
    ends = {"xref": "paper", "x0": 0, "x1": 1, "y0": value, "y1": value}
    if axis == "x":
        ends = {"yref": "paper", "y0": 0, "y1": 1, "x0": value, "x1": value}
    return {"type": "line", "line": {"color": MUTED, "width": 1.5, "dash": "6px,4px"}, **ends}


def _reference_name(text: str, **where: Any) -> dict[str, Any]:
    return {
        "text": text,
        "showarrow": False,
        "font": {"color": MUTED, "size": 12},
        "xref": "paper",
        "x": 1,
        "xanchor": "right",
        "yanchor": "bottom",
        **where,
    }


def elasticity_card(results: Results) -> Card:
    report = results.elasticity
    decision = report["decision"]
    found = {
        label: report["specifications"][key]["coefficients"]["log_price"]
        for key, label in SPECIFICATIONS.items()
    }
    rows = [(label, one["estimate"], *one["ci"]) for label, one in found.items()]
    labels = list(found)[::-1]
    values, low, high = np.array([row[1:] for row in rows], dtype=np.float64)[::-1].T
    figure = _figure(
        [
            go.Scatter(
                x=_rounded(values),
                y=labels,
                mode="markers",
                marker={"size": 10, "color": COLOR[STOCHASTIC]},
                error_x={
                    "type": "data",
                    "symmetric": False,
                    "array": _rounded(high - values),
                    "arrayminus": _rounded(values - low),
                    "color": COLOR[STOCHASTIC],
                    "thickness": 2,
                    "width": 0,
                },
                customdata=np.stack([low, high], axis=-1).tolist(),
                hovertemplate=(
                    "%{y}<br>%{x:.2f}, 95% interval %{customdata[0]:.2f} to"
                    " %{customdata[1]:.2f}<extra></extra>"
                ),
                showlegend=False,
            )
        ],
        320,
        xaxis=_axis("Own-price elasticity"),
        yaxis=_axis("", showgrid=False, automargin=True, tickfont={"color": INK}),
        shapes=[
            _reference_line("x", 0),
            {
                "type": "rect",
                "yref": "paper",
                "y0": 0,
                "y1": 1,
                "x0": decision["own"][0],
                "x1": decision["own"][1],
                "fillcolor": COLOR[STOCHASTIC],
                "opacity": 0.12,
                "line": {"width": 0},
                "layer": "below",
            },
        ],
    )
    strict = rows[0]
    measured = decision["source"] == "measured"
    text = (
        "Tariffs follow the clock, and so do drivers, so comparing hours shows an association, not"
        " an effect. Comparing the same zone and hour across days is stricter. It gives"
        f" {strict[1]:.2f} with a 95% interval from {strict[2]:.2f} to {strict[3]:.2f}. "
        + (
            "It passed the rule set before the estimate, so the optimizer uses it."
            if measured
            else "That settles nothing, so the optimizer uses an assumed range instead:"
            f" {decision['own'][0]} to {decision['own'][1]} (shaded). It is an assumption, not a"
            " measurement."
        )
    )
    table = [[label, f"{mid:.2f}", f"{a:.2f} to {b:.2f}"] for label, mid, a, b in rows]
    head = ["Comparison", "Elasticity", "95% interval"]
    return Card("elasticity", "What the data say about price response", text, figure, head, table)


def zone_card(results: Results) -> tuple[Card, dict[str, dict[str, list[float]]]]:
    """Forecast, real load and simulated load for one zone, with the data of the largest zones."""
    frames = {
        "low": results.predictions.pivot(index="timestamp", columns="zone_id", values="low_kwh"),
        "high": results.predictions.pivot(index="timestamp", columns="zone_id", values="high_kwh"),
        "forecast": results.predictions.pivot(
            index="timestamp", columns="zone_id", values="forecast_kwh"
        ),
        "actual": results.matrix(HISTORICAL, "demand_kwh"),
        "optimized": results.matrix(STOCHASTIC, "demand_kwh"),
        "limit": results.matrix(STOCHASTIC, "limit_kw"),
    }
    largest = frames["actual"].sum().nlargest(ZONES_IN_DETAIL).index
    data = {
        str(zone): {name: _rounded(frame[zone], 1) for name, frame in frames.items()}
        for zone in largest
    }
    stamps = [stamp.strftime("%Y-%m-%d %H:%M") for stamp in frames["actual"].index]
    first = data[str(largest[0])]
    wash = {"mode": "lines", "line": {"width": 0}, "hoverinfo": "skip"}
    figure = _figure(
        [
            go.Scatter(x=stamps, y=first["low"], showlegend=False, **wash),
            go.Scatter(
                x=stamps,
                y=first["high"],
                name="80% forecast interval",
                fill="tonexty",
                fillcolor="rgba(156,156,156,0.18)",
                **wash,
            ),
            _line(
                stamps, first["forecast"], "Forecast", COLOR[FLAT], hovertemplate="%{y:,.0f} kWh"
            ),
            _line(stamps, first["actual"], "Real load", MUTED, hovertemplate="%{y:,.0f} kWh"),
            _line(
                stamps,
                first["optimized"],
                "Simulated load, optimized tariff",
                COLOR[STOCHASTIC],
                hovertemplate="%{y:,.0f} kWh",
            ),
            go.Scatter(
                x=stamps,
                y=first["limit"],
                name="Assumed limit",
                mode="lines",
                line={"color": MUTED, "width": 1.5, "dash": "6px,4px", "shape": "hv"},
                hovertemplate="%{y:,.0f} kW",
            ),
        ],
        440,
        hovermode="x unified",
        xaxis=_axis("", showgrid=False),
        yaxis=_axis("Energy per hour, kWh", rangemode="tozero"),
    )
    intervals = results.forecast["holdout"]["intervals"]["calibrated"]
    text = (
        f"Pick one of the {ZONES_IN_DETAIL} zones with the most energy. The band is the forecast"
        " made before each day began. Over all zones it covered"
        f" {100 * intervals['coverage']:.0f}% of the hours. The real load happened at the"
        " historical prices. The blue line is the simulator's answer to the optimized ones."
    )
    head = ["Hour", "Forecast", "Low", "High", "Real load", "Optimized", "Limit"]
    names = ("forecast", "low", "high", "actual", "optimized", "limit")
    rows = [
        [stamp, *(f"{first[name][hour]:,.0f}" for name in names)]
        for hour, stamp in enumerate(stamps)
    ]
    return Card("zone", "One zone in detail", text, figure, head, rows), data


# --- Page -----------------------------------------------------------------------------------


def tiles(results: Results) -> list[tuple[str, str, str]]:
    """Label, value and note of each headline number."""
    report = results.benchmark
    before, after = report["policies"][HISTORICAL], report["policies"][STOCHASTIC]
    gains = report["random_worlds"]["policies"][STOCHASTIC]["gain_pct"]
    bill = report["fairness"]["average and bill"]
    scores = results.forecast["holdout"]["scores"]
    simple = "7-day same-hour mean"

    def gain(reference: str) -> tuple[str, str]:
        found = gains[f"operating_value_vs_{reference}"]
        return _signed(found["mean"], 0), f"{found['low']:+.0f}% to {found['high']:+.0f}%"

    against_old, against_flat = gain(HISTORICAL), gain(FLAT)
    worlds = report["random_worlds"]["worlds"]
    return [
        (
            "Operating value against the historical tariff",
            against_old[0],
            f"{against_old[1]} in {worlds} simulated worlds",
        ),
        (
            "Against a flat tariff with the same daily average",
            against_flat[0],
            f"{against_flat[1]} in the same worlds",
        ),
        (
            "What customers pay per kWh",
            _signed(_change(after["average_price_paid"], before["average_price_paid"])),
            f"{before['average_price_paid']:.2f} to {after['average_price_paid']:.2f} CNY",
        ),
        (
            "Operating value if the usual bill may not rise",
            _signed(_change(bill["operating_value_cny"], before["operating_value_cny"])),
            f"margin {_signed(_change(bill['margin_cny'], before['margin_cny']))}",
        ),
        (
            "Energy above the assumed grid limit",
            _signed(_change(after["overload_kwh"], before["overload_kwh"]), 0),
            f"{before['overload_kwh'] / 1e3:.0f} to {after['overload_kwh'] / 1e3:.0f} MWh",
        ),
        (
            "Forecast error (WAPE)",
            f"{100 * scores[results.forecast['winner']]['wape']:.1f}%",
            f"{100 * scores[simple]['wape']:.1f}% for the {simple}",
        ),
    ]


def assumptions(results: Results) -> list[tuple[str, str]]:
    assumed = results.benchmark["assumed"]
    costs, limits, response = assumed["costs"], assumed["limits"], assumed["demand_response"]
    energy = costs["energy_per_kwh"]["base"]
    return [
        (
            "Energy cost",
            f"{energy['valley']} CNY/kWh from {_clock(costs['valley_hours'])}, {energy['peak']} in"
            f" peak hours, {energy['shoulder']} otherwise",
        ),
        ("Peak charge", f"{costs['peak_charge_per_kw_day']} CNY per kW and day, per zone"),
        ("Overload", f"{costs['overload_per_kwh']} CNY per kWh above the local limit"),
        (
            "Local limit",
            f"{limits['grid_share_of_peak']} x the highest load the zone has carried before",
        ),
        (
            "Price response",
            f"own-price elasticity {response['own'][0]} to {response['own'][1]}, shifting to"
            f" neighbouring hours {response['adjacent_cross'][0]} to"
            f" {response['adjacent_cross'][1]}",
        ),
    ]


def _table(head: Sequence[str], rows: Sequence[Sequence[Any]], key: str) -> str:
    def cells(tag: str, values: Sequence[Any]) -> str:
        return "".join(f"<{tag}>{escape(str(value))}</{tag}>" for value in values)

    body = "".join(f"<tr>{cells('td', row)}</tr>" for row in rows)
    return (
        f'<details><summary>Show the numbers</summary><div class="scroll"><table id="{key}-table">'
        f"<thead><tr>{cells('th', head)}</tr></thead><tbody>{body}</tbody></table></div></details>"
    )


def _section(card: Card, control: str = "") -> str:
    title = escape(card.title)
    return (
        f'<section class="card"><h2>{title}</h2><p>{escape(card.text)}</p>{control}'
        f'<div class="plot"><div id="{card.key}" role="img" aria-label="{title}"></div></div>'
        f"{_table(card.head, card.rows, card.key)}</section>"
    )


def _script(value: Any) -> str:
    """JSON that is safe inside a script element."""
    return json.dumps(value, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")


def render(results: Results) -> str:
    zone, zone_data = zone_card(results)
    cards = [
        hourly_card(results),
        heatmap_card(results),
        pareto_card(results),
        stress_card(results),
        elasticity_card(results),
        zone,
    ]
    options = "".join(f"<option>{key}</option>" for key in zone_data)
    picker = f'<label class="picker">Zone <select id="zone-picker">{options}</select></label>'
    days, manifest = results.benchmark["days"], results.manifest
    return Template(TEMPLATE.read_text(encoding="utf-8")).substitute(
        days=f"{days[0]} to {days[-1]}",
        policies=len(results.benchmark["policies"]),
        zones=results.benchmark["zones"],
        tiles="".join(
            f'<div class="tile"><span>{escape(label)}</span><strong>{escape(value)}</strong>'
            f"<small>{escape(note)}</small></div>"
            for label, value, note in tiles(results)
        ),
        cards="".join(_section(card, picker if card is zone else "") for card in cards),
        assumptions="".join(
            f"<dt>{escape(name)}</dt><dd>{escape(value)}</dd>"
            for name, value in assumptions(results)
        ),
        run_id=escape(manifest["run_id"]),
        commit=escape(str(manifest["git_sha"])[:12]),
        created=escape(manifest["created_utc"]),
        dataset=escape(manifest["dataset"]["name"]),
        plotly=get_plotlyjs(),
        figures=_script({card.key: json.loads(card.figure.to_json()) for card in cards}),
        zone_data=_script(zone_data),
    )


def write_dashboard(run: Run, path: Path) -> Path:
    path.write_text(render(Results.load(run)), encoding="utf-8", newline="\n")
    return path
