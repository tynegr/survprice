"""Logistic demand around a midpoint price."""

from dataclasses import dataclass

import numpy as np

from ._base import Array, Distribution, finite, positive, softplus_remainder


@dataclass(frozen=True)
class Logistic(Distribution):
    """Evaluate a logistic willingness-to-pay distribution at nonnegative prices.

    Parameters
    ----------
    location : float
        Finite midpoint price. This distribution allows negative willingness
        to pay, so survival at zero can be below one.
    scale : float
        Positive finite spread in price units. Smaller values give steeper curves.
    """

    location: float
    scale: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "location", finite(self.location, "location"))
        object.__setattr__(self, "scale", positive(self.scale, "scale"))

    def _log_survival(self, price: Array) -> Array:
        return -np.logaddexp(0, (price - self.location) / self.scale)

    def _hazard(self, price: Array) -> Array:
        return np.exp(-np.logaddexp(0, (self.location - price) / self.scale)) / self.scale

    def _log_ratio(self, start: Array, end: Array) -> Array:
        delta = np.maximum(start, self.location) - np.maximum(end, self.location)
        return delta / self.scale + (
            softplus_remainder((start - self.location) / self.scale)
            - softplus_remainder((end - self.location) / self.scale)
        )
