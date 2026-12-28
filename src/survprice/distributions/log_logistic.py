"""Log-logistic demand with bounded elasticity."""

from dataclasses import dataclass

import numpy as np

from ._base import Array, log_relative, required, softplus_remainder
from ._shape_scale import ShapeScale


@dataclass(frozen=True)
class LogLogistic(ShapeScale):
    """Evaluate a log-logistic distribution of willingness to pay.

    Parameters
    ----------
    shape : float, optional
        Positive finite magnitude approached by elasticity at high prices.
    scale : float, optional
        Positive finite median willingness to pay in price units.

    Notes
    -----
    For shape below one the hazard at zero is positive infinity.
    """

    def _log_survival(self, price: Array) -> Array:
        return -np.logaddexp(0.0, self._log_power(price))

    def _elasticity(self, price: Array) -> Array:
        return -required(self.shape) * np.exp(-np.logaddexp(0.0, -self._log_power(price)))

    def _hazard(self, price: Array) -> Array:
        scale = required(self.scale)
        # Above the median, factor x**shape out of both terms before taking logs.
        log_x = log_relative(price, scale)
        numerator = self._log_power_derivative(np.minimum(price, scale))
        return np.exp(
            numerator - np.maximum(0, log_x) - softplus_remainder(required(self.shape) * log_x)
        )

    def _log_ratio(self, start: Array, end: Array) -> Array:
        scale = required(self.scale)
        delta = log_relative(np.maximum(start, scale), np.maximum(end, scale))
        return required(self.shape) * delta + (
            softplus_remainder(self._log_power(start))
            - softplus_remainder(self._log_power(end))
        )
