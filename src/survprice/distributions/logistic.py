"""Logistic demand around a midpoint price."""

from dataclasses import dataclass

import numpy as np

from ._base import Array, Distribution, finite, positive, required, softplus_remainder


@dataclass(frozen=True)
class Logistic(Distribution):
    """Evaluate a logistic willingness-to-pay distribution at nonnegative prices.

    Parameters
    ----------
    location : float, optional
        Finite midpoint price. This distribution allows negative willingness
        to pay, so survival at zero can be below one.
    scale : float, optional
        Positive finite spread in price units. Smaller values give steeper curves.
    """

    location: float | None = None
    scale: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "location", finite(self.location, "location"))
        object.__setattr__(self, "scale", positive(self.scale, "scale"))

    def _log_survival(self, price: Array) -> Array:
        return -np.logaddexp(0, (price - required(self.location)) / required(self.scale))

    def _hazard(self, price: Array) -> Array:
        scale = required(self.scale)
        return np.exp(-np.logaddexp(0, (required(self.location) - price) / scale)) / scale

    def _log_ratio(self, start: Array, end: Array) -> Array:
        location = required(self.location)
        scale = required(self.scale)
        delta = np.maximum(start, location) - np.maximum(end, location)
        return delta / scale + (
            softplus_remainder((start - location) / scale)
            - softplus_remainder((end - location) / scale)
        )
