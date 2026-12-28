"""Exponential price response with a constant hazard."""

from dataclasses import dataclass
from math import isfinite
from numbers import Real

import numpy as np
from numpy.typing import ArrayLike, NDArray

_Result = float | NDArray[np.float64]


def _prices(value: ArrayLike, name: str = "price") -> NDArray[np.float64]:
    raw = np.asarray(value)
    if raw.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain real numbers.")
    prices = raw.astype(np.float64, copy=False)
    if not np.all(np.isfinite(prices)) or np.any(prices < 0):
        raise ValueError(f"{name} must contain finite, nonnegative prices.")
    return prices


def _result(value: ArrayLike) -> _Result:
    array = np.asarray(value, dtype=np.float64)
    return float(array) if array.ndim == 0 else array


@dataclass(frozen=True)
class Exponential:
    """Evaluate exponential demand given a known rate.

    Parameters
    ----------
    rate : float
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

    rate: float

    def __post_init__(self) -> None:
        if (
            isinstance(self.rate, (bool, np.bool_))
            or not isinstance(self.rate, Real)
            or not isfinite(self.rate)
            or self.rate <= 0
        ):
            raise ValueError("rate must be finite and positive.")
        object.__setattr__(self, "rate", float(self.rate))

    def log_survival(self, price: ArrayLike) -> _Result:
        """Return log survival, including in the tail where survival rounds to zero."""
        with np.errstate(over="raise"):
            return _result(-self.rate * _prices(price))

    def survival(self, price: ArrayLike) -> _Result:
        """Return the probability of willingness to pay at least the given price."""
        with np.errstate(under="ignore"):
            return _result(np.exp(self.log_survival(price)))

    def hazard(self, price: ArrayLike) -> _Result:
        """Return the constant hazard in reciprocal price units."""
        return _result(np.full_like(_prices(price), self.rate))

    def elasticity(self, price: ArrayLike) -> _Result:
        """Return point elasticity, equal to log survival for this distribution."""
        return self.log_survival(price)

    def demand_ratio(self, from_price: ArrayLike, to_price: ArrayLike) -> _Result:
        """Return demand at the proposed price divided by demand at the original price."""
        start = _prices(from_price, "from_price")
        end = _prices(to_price, "to_price")
        with np.errstate(over="raise", under="ignore"):
            return _result(np.exp(self.rate * (start - end)))
