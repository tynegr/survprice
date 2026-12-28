"""Exponential price response with a constant hazard."""

from dataclasses import dataclass

import numpy as np

from ._base import Array, Distribution, positive, required


@dataclass(frozen=True)
class Exponential(Distribution):
    """Evaluate exponential demand given a known rate.

    Parameters
    ----------
    rate : float, optional
        Positive finite hazard per unit of price.

    Notes
    -----
    Prices must be finite and nonnegative. Scalar inputs return Python
    floats. Array inputs follow NumPy broadcasting and return float64 arrays.

    Examples
    --------
    >>> model = Exponential(rate=0.01)
    >>> model.elasticity(100)
    -1.0
    """

    rate: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "rate", positive(self.rate, "rate"))

    def _log_survival(self, price: Array) -> Array:
        return -required(self.rate) * price

    def _hazard(self, price: Array) -> Array:
        return np.full_like(price, required(self.rate))

    def _log_ratio(self, start: Array, end: Array) -> Array:
        return required(self.rate) * (start - end)
