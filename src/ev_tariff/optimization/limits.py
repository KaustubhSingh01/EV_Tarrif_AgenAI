"""How much each zone can carry.

The charger limit is measured. The grid limits are assumed, because the dataset has none.
"""

import numpy as np

from ev_tariff.data.panel import BoolArray, CityPanel, FloatArray
from ev_tariff.optimization.formulation import Feeders
from ev_tariff.optimization.rules import HOURS_PER_DAY


def charger_limit(history: CityPanel, quantile: float) -> FloatArray:
    """The most energy the chargers of each zone can deliver in one hour, in kWh."""
    used = history.pile_hours > 0
    rate = np.divide(history.energy, history.pile_hours, out=np.zeros_like(used, float), where=used)
    piles = history.zones["pile_count"].to_numpy(dtype=np.float64)
    power = np.array([np.quantile(r[u], quantile) for r, u in zip(rate.T, used.T, strict=True)])
    return piles * power


def local_limit(history: CityPanel, charger: FloatArray, share_of_peak: float) -> FloatArray:
    """Assumed grid limit of each zone: a share of the highest load it has carried so far."""
    return np.minimum(charger, share_of_peak * history.energy.max(axis=0))


def neighbourhoods(history: CityPanel, count: int) -> BoolArray:
    """Groups of nearby zones, made by halving the largest group along its longer side."""
    where = history.zones[["longitude", "latitude"]].to_numpy(dtype=np.float64)
    where = where * np.array([np.cos(np.radians(where[:, 1].mean())), 1.0])
    groups = [np.arange(history.n_zones)]
    while len(groups) < min(count, history.n_zones):
        largest = groups.pop(int(np.argmax([group.size for group in groups])))
        side = int(np.argmax(np.ptp(where[largest], axis=0)))
        ordered = largest[np.argsort(where[largest, side], kind="stable")]
        groups += np.array_split(ordered, 2)
    members = np.zeros((len(groups), history.n_zones), dtype=bool)
    for index, group in enumerate(groups):
        members[index, group] = True
    return members


def feeder_limits(history: CityPanel, count: int, share_of_peak: float) -> Feeders:
    """Assumed limits on the combined load of neighbouring zones."""
    members = neighbourhoods(history, count)
    load = history.energy @ members.T.astype(np.float64)
    return Feeders(members, share_of_peak * load.max(axis=0))


def whole_day(limit: FloatArray) -> FloatArray:
    return np.tile(limit, (HOURS_PER_DAY, 1))
