"""The saved results of one run as headlines, sentences and tables.

The dashboard and the README take their words and numbers from here, so they cannot disagree.
Nothing is modelled. Every number is read from the files of the run.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Self

import numpy as np
import pandas as pd

from ev_tariff.artifacts import (
    BENCHMARK_REPORT,
    ELASTICITY_REPORT,
    FORECAST_REPORT,
    PREDICTIONS_FILE,
    QUALITY_REPORT,
    TARIFFS_FILE,
    Run,
    read_json,
)
from ev_tariff.simulation.benchmark import (
    AT_CAP,
    FLAT,
    HISTORICAL,
    ORACLE,
    POINT,
    STOCHASTIC,
    TIME_OF_USE,
)

NAME = {
    HISTORICAL: "Historical tariff",
    FLAT: "Flat, same daily average",
    AT_CAP: "Flat at the highest price",
    TIME_OF_USE: "Time of use",
    POINT: "Optimizer, single forecast",
    STOCHASTIC: "Risk-aware optimizer (used)",
    ORACLE: "Perfect foresight",
}
WITHOUT_CAP = "Optimizer without the average cap"
SAME_BILL = "Optimizer, usual bill held constant"
SPECIFICATIONS = {
    "E1-strict": "Across days (decides)",
    "E1-strict Poisson, robustness only": "Across days, Poisson",
    "E1 log-log, demand + 1": "Across hours",
    "E1 Poisson (PPML)": "Across hours, Poisson",
}


@dataclass(frozen=True)
class Results:
    manifest: dict[str, Any]
    quality: dict[str, Any]
    elasticity: dict[str, Any]
    forecast: dict[str, Any]
    benchmark: dict[str, Any]
    tariffs: pd.DataFrame
    predictions: pd.DataFrame

    @classmethod
    def load(cls, run: Run) -> Self:
        predictions = pd.read_parquet(run.folder / PREDICTIONS_FILE)
        return cls(
            manifest=run.manifest,
            quality=read_json(run.folder / QUALITY_REPORT),
            elasticity=read_json(run.folder / ELASTICITY_REPORT),
            forecast=read_json(run.folder / FORECAST_REPORT),
            benchmark=read_json(run.folder / BENCHMARK_REPORT),
            tariffs=pd.read_parquet(run.folder / TARIFFS_FILE),
            predictions=predictions[predictions["block"] == "holdout"],
        )

    @property
    def days(self) -> str:
        days = self.benchmark["days"]
        return f"{days[0]} to {days[-1]}"

    def matrix(self, policy: str, column: str) -> pd.DataFrame:
        """Hours by zones."""
        rows = self.tariffs[self.tariffs["policy"] == policy]
        return rows.pivot(index="timestamp", columns="zone_id", values=column)


@dataclass(frozen=True)
class Tariff:
    """One line of the comparison between tariffs."""

    name: str
    scores: dict[str, Any]
    breaks_rules: bool
    used: bool

    @property
    def label(self) -> str:
        return self.name + ", breaks a price rule" * self.breaks_rules


def signed(value: float, digits: int = 1) -> str:
    return f"{value:+.{digits}f}%"


def change(new: float, old: float) -> float:
    """In percent."""
    return 100 * (new / old - 1)


def clock(hours: Sequence[int]) -> str:
    """Hours of the day as clock times, one range for every unbroken block."""
    starts = [hour for hour in hours if hour - 1 not in hours]
    ends = [hour + 1 for hour in hours if hour + 1 not in hours]
    pairs = zip(sorted(starts), sorted(ends), strict=True)
    return " and ".join(f"{start:02d}:00 to {end:02d}:00" for start, end in pairs)


def gain(row: dict[str, Any], policy: str) -> float:
    """Operating value against the historical tariff, for one row of a sweep."""
    return change(row[policy]["operating_value_cny"], row[HISTORICAL]["operating_value_cny"])


def best_simple_forecast(forecast: dict[str, Any]) -> str:
    """The baseline with the smallest error on the test days."""
    holdout = forecast["holdout"]
    return min(holdout["winner_against"], key=lambda name: float(holdout["scores"][name]["wape"]))


def _stronger_reactions(results: Results) -> list[tuple[str, str, str]]:
    """The gain at the strongest reaction tested, if that lies beyond the range in use."""
    stress = results.benchmark["stress_own_elasticity"]
    strongest_assumed = float(results.benchmark["assumed"]["demand_response"]["own"][0])
    found = {
        level: signed(gain(stress[level], STOCHASTIC))
        for level in stress_levels(results)
        if float(level) < strongest_assumed
    }
    if not found:
        return []
    (worst, value), *others = found.items()
    note = "".join(f", {other} at {level}" for level, other in others)
    return [
        (
            "Operating value if drivers react more strongly",
            value,
            f"at an elasticity of {worst}{note}",
        )
    ]


def tiles(results: Results) -> list[tuple[str, str, str]]:
    """Label, value and note of each headline number. The gain is followed by what it costs."""
    report = results.benchmark
    before, after = report["policies"][HISTORICAL], report["policies"][STOCHASTIC]
    gains = report["random_worlds"]["policies"][STOCHASTIC]["gain_pct"]
    bill = report["fairness"]["average and bill"]
    scores, winner = results.forecast["holdout"]["scores"], results.forecast["winner"]
    simple = scores[best_simple_forecast(results.forecast)]

    def in_worlds(reference: str) -> tuple[str, str]:
        found = gains[f"operating_value_vs_{reference}"]
        return signed(found["mean"], 0), f"{found['low']:+.0f}% to {found['high']:+.0f}%"

    against_old, against_flat = in_worlds(HISTORICAL), in_worlds(FLAT)
    worlds = report["random_worlds"]["worlds"]
    return [
        (
            "Operating value against the historical tariff",
            against_old[0],
            f"{against_old[1]} in {worlds} simulated worlds",
        ),
        (
            "What customers pay per kWh",
            signed(change(after["average_price_paid"], before["average_price_paid"])),
            f"{before['average_price_paid']:.2f} to {after['average_price_paid']:.2f} CNY",
        ),
        (
            "Operating value if the usual bill may not rise",
            signed(change(bill["operating_value_cny"], before["operating_value_cny"])),
            f"margin {signed(change(bill['margin_cny'], before['margin_cny']))}",
        ),
        *_stronger_reactions(results),
        (
            "Operating value against a flat tariff with the same daily average",
            against_flat[0],
            f"{against_flat[1]} in {worlds} simulated worlds",
        ),
        (
            "Energy above the assumed grid limit",
            signed(change(after["overload_kwh"], before["overload_kwh"]), 0),
            f"{before['overload_kwh'] / 1e3:.0f} to {after['overload_kwh'] / 1e3:.0f} MWh",
        ),
        (
            "Forecast error (WAPE)",
            f"{100 * scores[winner]['wape']:.1f}%",
            f"{100 * simple['wape']:.1f}% for the best simple method",
        ),
    ]


def assumptions(results: Results) -> list[tuple[str, str]]:
    assumed = results.benchmark["assumed"]
    costs, limits, response = assumed["costs"], assumed["limits"], assumed["demand_response"]
    energy = costs["energy_per_kwh"]["base"]
    return [
        (
            "Energy cost",
            f"{energy['valley']} CNY/kWh from {clock(costs['valley_hours'])}, {energy['peak']} from"
            f" {clock(costs['peak_hours'])}, {energy['shoulder']} otherwise",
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


def gain_by_source(results: Results) -> dict[str, float]:
    """Splits the gain in operating value over the historical tariff, central case, in CNY."""
    report = results.benchmark
    costs, days = report["assumed"]["costs"], len(report["days"])
    energy, hours = costs["energy_per_kwh"]["base"], np.arange(24)
    night = np.isin(hours, costs["valley_hours"])
    peak = np.isin(hours, costs["peak_hours"])
    cost = np.select([night, peak], [energy["valley"], energy["peak"]], energy["shoulder"])

    def parts(policy: str) -> tuple[float, float, float]:
        profile, scores = report["hourly"][policy], report["policies"][policy]
        margin = days * np.array(profile["load_kw"]) * (np.array(profile["price_paid"]) - cost)
        charges = scores["operating_value_cny"] - scores["margin_cny"]
        return float(margin[night].sum()), float(margin[~night].sum()), float(charges)

    before, after = parts(HISTORICAL), parts(STOCHASTIC)
    names = ("night", "other hours", "peaks and overload")
    return {name: new - old for name, new, old in zip(names, after, before, strict=True)}


def where_the_gain_comes_from(results: Results) -> str:
    hourly = results.benchmark["hourly"]
    before, after = hourly[HISTORICAL], hourly[STOCHASTIC]
    night = results.benchmark["assumed"]["costs"]["valley_hours"]
    day = [hour for hour in range(24) if hour not in night]
    source = {name: f"{value / 1e3:+,.0f}" for name, value in gain_by_source(results).items()}

    def paid(profile: dict[str, list[float]], hours: list[int]) -> float:
        load, price = np.array(profile["load_kw"])[hours], np.array(profile["price_paid"])[hours]
        return float((load * price).sum() / load.sum())

    load = np.array(before["load_kw"])
    return (
        f"{100 * load[night].sum() / load.sum():.0f}% of the energy is sold from {clock(night)}."
        f" There the price paid goes from {paid(before, night):.2f} to {paid(after, night):.2f}"
        f" CNY/kWh and the margin changes by {source['night']} thousand CNY. In the other hours the"
        f" price goes from {paid(before, day):.2f} to {paid(after, day):.2f} and the margin changes"
        f" by {source['other hours']} thousand. Peak charges and overloads account for the"
        f" remaining {source['peaks and overload']} thousand. This is possible because the rule"
        " caps the plain average of the 24 hourly prices: a dearer hour with many customers can be"
        " offset by a cheaper hour with few."
    )


def compared_tariffs(results: Results) -> list[Tariff]:
    """Every tariff of the central case, from the cheapest for customers to the dearest."""
    policies, fairness = results.benchmark["policies"], results.benchmark["fairness"]
    found = [
        Tariff(NAME[name], row, bool(row["rule_violations"]), name == STOCHASTIC)
        for name, row in policies.items()
    ]
    found += [
        Tariff(WITHOUT_CAP, fairness["none"], True, False),
        Tariff(SAME_BILL, fairness["average and bill"], False, False),
    ]
    return sorted(found, key=lambda tariff: float(tariff.scores["average_price_paid"]))


def history_and_rules(results: Results) -> str:
    """The real tariff is the yardstick, but nobody made it under the rules of this project."""
    broken = [
        text.split(",")[0].replace(": ", " in ").replace(" 1 zones", " 1 zone")
        for text in results.benchmark["policies"][HISTORICAL]["rule_violations"]
    ]
    if not broken:
        return "The historical tariff was not made under these rules, but it keeps them."
    return (
        "The historical tariff was not made under these rules. On at least one test day it breaks"
        f" them: {', '.join(broken)}."
    )


def stress_levels(results: Results) -> list[str]:
    """Elasticities of the stress test, the strongest reaction first."""
    return sorted(results.benchmark["stress_own_elasticity"], key=float)


def stress_table(results: Results, policies: Sequence[str]) -> tuple[list[str], list[list[str]]]:
    stress = results.benchmark["stress_own_elasticity"]
    rows = [
        [level, *(signed(gain(stress[level], policy)) for policy in policies)]
        for level in stress_levels(results)
    ]
    return ["Elasticity", *(NAME[policy] for policy in policies)], rows


def stress_text(results: Results) -> str:
    worst = stress_levels(results)[0]
    row = results.benchmark["stress_own_elasticity"][worst]
    return (
        "Each tariff was set without knowing how drivers would react."
        f" At an elasticity of {worst} the risk-aware tariff ends"
        f" {signed(gain(row, STOCHASTIC))} against the historical one, the single-forecast tariff"
        f" {signed(gain(row, POINT))}."
    )


def measured_responses(results: Results) -> list[tuple[str, float, float, float]]:
    """Label, elasticity and 95% interval of each comparison. The first one decides."""
    found = results.elasticity["specifications"]
    rows = []
    for key, label in SPECIFICATIONS.items():
        price = found[key]["coefficients"]["log_price"]
        low, high = price["ci"]
        rows.append((label, float(price["estimate"]), float(low), float(high)))
    return rows


def response_table(results: Results) -> tuple[list[str], list[list[str]]]:
    rows = [
        [label, f"{middle:.2f}", f"{low:.2f} to {high:.2f}"]
        for label, middle, low, high in measured_responses(results)
    ]
    return ["Comparison", "Elasticity", "95% interval"], rows


def response_text(results: Results) -> str:
    _, middle, low, high = measured_responses(results)[0]
    decision = results.elasticity["decision"]
    start = (
        "Tariffs follow the clock, and so do drivers, so comparing hours shows an association, not"
        " an effect. Comparing the same zone and hour across days is stricter. It gives"
        f" {middle:.2f} with a 95% interval from {low:.2f} to {high:.2f}."
    )
    if decision["source"] == "measured":
        return f"{start} It passed the rule set before the estimate, so the optimizer uses it."
    return (
        f"{start} That settles nothing, so the optimizer uses an assumed range instead:"
        f" {decision['own'][0]} to {decision['own'][1]}. It is an assumption, not a measurement."
    )
