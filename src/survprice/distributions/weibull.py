"""Weibull demand with a power-shaped hazard."""

from dataclasses import dataclass

import numpy as np

from ._base import Array, log_relative, required
from ._shape_scale import ShapeScale


@dataclass(frozen=True)
class Weibull(ShapeScale):
    """Evaluate demand with increasing, constant or decreasing hazard.

    Parameters
    ----------
    shape : float, optional
        Positive finite exponent. At shape one the hazard is constant.
    scale : float, optional
        Positive finite price where survival equals exp(-1).

    Notes
    -----
    For shape below one the hazard at zero is positive infinity.
    """

    def _log_survival(self, price: Array) -> Array:
        return -np.exp(self._log_power(price))

    def _elasticity(self, price: Array) -> Array:
        return required(self.shape) * self._log_survival(price)

    def _hazard(self, price: Array) -> Array:
        return np.exp(self._log_power_derivative(price))

    def _log_ratio(self, start: Array, end: Array) -> Array:
        scale = required(self.scale)
        # Factor out the larger power before subtracting almost equal values.
        high = np.where(start == end, scale, np.maximum(start, end))
        low = np.where(start == end, scale, np.minimum(start, end))
        delta = self._log_survival(high) * np.expm1(
            required(self.shape) * log_relative(low, high)
        )
        return np.where(start > end, delta, -delta)
