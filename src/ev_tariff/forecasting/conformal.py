"""Conformalized quantile regression: widen model intervals until they cover past days as promised.

The correction is learned from out-of-sample predictions on earlier days, separately for zones of
different size, because small zones are much noisier. The usual guarantee assumes exchangeable
errors. Demand errors last for hours and days, so coverage is measured rather than taken as given.
"""

from dataclasses import dataclass
from typing import Self

import numpy as np

from ev_tariff.data.panel import FloatArray

SIZE_QUANTILES = (0.25, 0.5, 0.75, 0.9)


@dataclass(frozen=True)
class Calibration:
    edges: FloatArray  # zone levels in kWh per hour that separate the size classes
    corrections: FloatArray  # one per class, as a share of the zone level

    @classmethod
    def fit(
        cls,
        actual: FloatArray,
        low: FloatArray,
        high: FloatArray,
        level: FloatArray,
        coverage: float,
    ) -> Self:
        edges = np.quantile(level, SIZE_QUANTILES)
        size = np.digitize(level, edges)
        misses = np.maximum(low - actual, actual - high) / level
        corrections = []
        for group in range(len(SIZE_QUANTILES) + 1):
            scores = misses[size == group]
            rank = np.ceil((scores.size + 1) * coverage) / scores.size
            if rank > 1:
                raise ValueError(f"Only {scores.size} calibration rows for size class {group}")
            corrections.append(float(np.quantile(scores, rank, method="higher")))
        return cls(edges, np.array(corrections))

    def apply(
        self, low: FloatArray, high: FloatArray, level: FloatArray
    ) -> tuple[FloatArray, FloatArray]:
        shift = self.corrections[np.digitize(level, self.edges)] * level
        lower = np.maximum(low - shift, 0.0)
        return lower, np.maximum(high + shift, lower)
