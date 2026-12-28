"""Shared input checks and numerical conventions for price curves."""

from abc import ABC, abstractmethod
from math import isfinite
from numbers import Real

import numpy as np
from numpy.typing import ArrayLike, NDArray

Array = NDArray[np.float64]
Result = float | Array


def required(value: float | None) -> float:
    if value is None:
        raise ValueError("Supply all distribution parameters or call PriceSurvival.fit first.")
    return value


def finite(value: float | None, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"{name} must be a finite real number.")
    return float(value)


def positive(value: float | None, name: str) -> float | None:
    value = finite(value, name)
    if value is not None and value <= 0:
        raise ValueError(f"{name} must be positive.")
    return value


def _prices(value: ArrayLike, name: str = "price") -> Array:
    raw = np.asarray(value)
    if raw.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain real numbers.")
    prices = raw.astype(np.float64, copy=False)
    if not np.all(np.isfinite(prices)) or np.any(prices < 0):
        raise ValueError(f"{name} must contain finite, nonnegative prices.")
    return prices


def _result(value: ArrayLike) -> Result:
    array = np.asarray(value, dtype=np.float64)
    return float(array) if array.ndim == 0 else array


def log_relative(value: Array, reference: Array | float) -> Array:
    """Compute log(value/reference) for nonnegative values and positive references."""
    # Nearby prices can have identical logarithms. A direct ratio can overflow far apart.
    delta = value - reference
    near = np.abs(delta) <= 0.5 * reference
    relative = np.divide(delta, reference, out=np.zeros_like(delta), where=near)
    with np.errstate(divide="ignore"):
        return np.where(near, np.log1p(relative), np.log(value) - np.log(reference))


def softplus_remainder(x: Array) -> Array:
    """Return log(1 + exp(x)) minus max(x, 0) without subtracting large numbers."""
    return np.logaddexp(0.0, -np.abs(x))


class Distribution(ABC):
    """Evaluate prices as float64 arrays and return plain floats for scalar inputs."""

    def log_survival(self, price: ArrayLike) -> Result:
        """Return log survival, including in the tail where survival rounds to zero."""
        with np.errstate(over="raise", under="ignore", invalid="raise"):
            return _result(self._log_survival(_prices(price)))

    def survival(self, price: ArrayLike) -> Result:
        """Return the probability of willingness to pay at least the given price."""
        with np.errstate(under="ignore"):
            return _result(np.exp(self.log_survival(price)))

    def hazard(self, price: ArrayLike) -> Result:
        """Return the negative slope of log survival per unit of price."""
        with np.errstate(over="raise", under="ignore", invalid="raise"):
            return _result(self._hazard(_prices(price)))

    def elasticity(self, price: ArrayLike) -> Result:
        """Return point elasticity, using the right-hand limit at zero."""
        with np.errstate(over="raise", under="ignore", invalid="raise"):
            return _result(self._elasticity(_prices(price)))

    def demand_ratio(self, from_price: ArrayLike, to_price: ArrayLike) -> Result:
        """Return demand at the proposed price divided by demand at the original price."""
        start = _prices(from_price, "from_price")
        end = _prices(to_price, "to_price")
        with np.errstate(over="raise", under="ignore", invalid="raise"):
            return _result(np.exp(self._log_ratio(start, end)))

    @abstractmethod
    def _log_survival(self, price: Array) -> Array: ...

    @abstractmethod
    def _hazard(self, price: Array) -> Array: ...

    def _elasticity(self, price: Array) -> Array:
        return -price * self._hazard(price)

    def _log_ratio(self, start: Array, end: Array) -> Array:
        return self._log_survival(end) - self._log_survival(start)
