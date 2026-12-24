"""How the optimizer believes demand reacts to price: an affine model around a reference tariff.

For one zone, with x = price - reference:

    demand[t] = base[t] + own[t] x[t] + sum over nearby hours k of shift[t, k] x[k]

`own` is negative. `shift` is non-negative and, in the optimizer's own model, symmetric: a higher
price in one hour sends some demand to nearby hours. Shifting never exceeds 90% of the own response,
so a price rise can move demand but never create it. That also makes revenue concave in price.

Elasticities describe relative price changes, and a straight line fits those only over a short
range. The slopes therefore follow the chord between the reference price and the zone's usual price
instead of the tangent at the reference. Where nights cost a third of the usual price, a tangent
would predict that demand vanishes long before the price is back to normal.

Arrays are hours by zones.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import sparse

from ev_tariff.data.panel import FloatArray

REACH = 2  # hours that demand can move, in either direction
DISTANCE_WEIGHT = (1.0, 0.5)  # a two-hour shift is half as likely as a one-hour shift
MAX_SHIFT_SHARE = 0.9


class CurvatureError(ValueError):
    """The demand model would make the optimization problem non-concave."""


@dataclass(frozen=True)
class Link:
    """How hours t and t + h exchange demand. Entries past the last pair of hours are zero."""

    forward: FloatArray  # response of demand at t + h to the price at t
    backward: FloatArray  # response of demand at t to the price at t + h

    @property
    def mean(self) -> FloatArray:
        return (self.forward + self.backward) / 2


@dataclass(frozen=True)
class Response:
    base: FloatArray
    reference: FloatArray
    own: FloatArray
    links: tuple[Link, ...]  # links[h - 1] covers hours that are h apart

    @property
    def shape(self) -> tuple[int, int]:
        return self.base.shape[0], self.base.shape[1]

    def demand(self, price: FloatArray) -> FloatArray:
        x = price - self.reference
        result = self.base + self.own * x
        for distance, link in enumerate(self.links, start=1):
            result[:-distance] += link.backward[:-distance] * x[distance:]
            result[distance:] += link.forward[:-distance] * x[:-distance]
        return result

    def shift_total(self) -> FloatArray:
        """Sum of all links of each hour, averaged over both directions."""
        return total_per_hour([link.mean for link in self.links])

    def matrix(self) -> FloatArray:
        """Zones by hours by hours: the slope of demand in each hour to the price in each hour."""
        hours, zones = self.shape
        full = np.zeros((zones, hours, hours))
        diagonal = np.arange(hours)
        full[:, diagonal, diagonal] = self.own.T
        for distance, link in enumerate(self.links, start=1):
            first = diagonal[:-distance]
            full[:, first, first + distance] = link.backward[:-distance].T
            full[:, first + distance, first] = link.forward[:-distance].T
        return full

    def operator(self) -> sparse.csr_matrix:
        """The same slopes as one sparse matrix acting on prices flattened hour by hour."""
        hours, zones = self.shape
        cell = np.arange(hours * zones).reshape(hours, zones)
        rows, columns, values = [cell], [cell], [self.own]
        for distance, link in enumerate(self.links, start=1):
            here, there = cell[:-distance], cell[distance:]
            rows += [here, there]
            columns += [there, here]
            values += [link.backward[:-distance], link.forward[:-distance]]
        flat = [
            np.concatenate([part.ravel() for part in parts]) for parts in (values, rows, columns)
        ]
        return sparse.csr_matrix((flat[0], (flat[1], flat[2])), shape=(cell.size, cell.size))


def total_per_hour(flows: Sequence[FloatArray]) -> FloatArray:
    """Add up what each hour exchanges with later and with earlier hours."""
    total = np.zeros_like(flows[0])
    for distance, flow in enumerate(flows, start=1):
        total += flow
        total[distance:] += flow[:-distance]
    return total


def logarithmic_mean(first: FloatArray, second: FloatArray) -> FloatArray:
    """The price m for which (first - second) / m equals log(first / second)."""
    gap = np.log(first / second)
    same = np.abs(gap) < 1e-6
    mean = np.divide(first - second, gap, out=np.zeros_like(first), where=~same)
    return np.where(same, (first + second) / 2, mean)


def affine_response(
    base: FloatArray,
    reference: FloatArray,
    own_elasticity: FloatArray | float,
    cross_elasticity: FloatArray | float,
    usual_price: FloatArray | None = None,
) -> Response:
    """Turn elasticities into slopes. Elasticities and the usual price are given per zone."""
    if (np.asarray(own_elasticity) > 0).any() or (np.asarray(cross_elasticity) < 0).any():
        raise ValueError(
            "Own elasticity cannot be positive and cross elasticity cannot be negative"
        )
    if not (np.isfinite(base) & (base >= 0) & np.isfinite(reference) & (reference > 0)).all():
        raise ValueError("Demand must be finite and not negative, reference prices positive")
    pivot = reference if usual_price is None else logarithmic_mean(reference, usual_price)
    own = own_elasticity * base / pivot
    flows = []
    for distance, weight in enumerate(DISTANCE_WEIGHT[:REACH], start=1):
        flow = np.zeros_like(base)
        flow[:-distance] = (
            cross_elasticity
            * weight
            * np.minimum(base[:-distance], base[distance:])
            / np.maximum(pivot[:-distance], pivot[distance:])
        )
        flows.append(flow)
    total = total_per_hour(flows)
    allowed = np.divide(
        -MAX_SHIFT_SHARE * own, total, out=np.ones_like(base), where=total > 0
    ).clip(max=1.0)
    for distance, flow in enumerate(flows, start=1):
        flow[:-distance] *= np.minimum(allowed[:-distance], allowed[distance:])
    return Response(base, reference, own, tuple(Link(flow, flow) for flow in flows))


def smallest_curvature(response: Response) -> float:
    """Smallest eigenvalue of -(B + B')/2 over all zones. Concavity needs it to be >= 0."""
    slopes = response.matrix()
    if not np.isfinite(slopes).all():
        raise CurvatureError("The slopes of the demand model are not finite")
    scale = np.abs(response.own).max(axis=0)
    scaled = slopes / np.where(scale > 0, scale, 1.0)[:, None, None]
    return float(np.linalg.eigvalsh(-(scaled + scaled.transpose(0, 2, 1)) / 2).min())


def check_curvature(response: Response, tolerance: float = 1e-9) -> float:
    smallest = smallest_curvature(response)
    if smallest < -tolerance:
        raise CurvatureError(f"Smallest eigenvalue {smallest:.3g} is negative")
    return smallest
