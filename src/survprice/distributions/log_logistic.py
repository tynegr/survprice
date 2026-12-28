"""Log-logistic demand with bounded elasticity."""

from dataclasses import dataclass

import numpy as np

from ._base import Array, log_relative, softplus_remainder
from ._shape_scale import ShapeScale


@dataclass(frozen=True)
class LogLogistic(ShapeScale):
    """Evaluate a log-logistic distribution of willingness to pay.

    Parameters
    ----------
    shape : float
        Positive finite magnitude approached by elasticity at high prices.
    scale : float
        Positive finite median willingness to pay in price units.

    Notes
    -----
    For shape below one the hazard at zero is positive infinity.
    """

    def _log_survival(self, price: Array) -> Array:
        return -np.logaddexp(0.0, self._log_power(price))

    def _elasticity(self, price: Array) -> Array:
        return -self.shape * np.exp(-np.logaddexp(0.0, -self._log_power(price)))

    def _hazard(self, price: Array) -> Array:
        # Above the median, factor x**shape out of both terms before taking logs.
        log_x = log_relative(price, self.scale)
        numerator = self._log_power_derivative(np.minimum(price, self.scale))
        return np.exp(numerator - np.maximum(0, log_x) - softplus_remainder(self.shape * log_x))

    def _log_ratio(self, start: Array, end: Array) -> Array:
        delta = log_relative(np.maximum(start, self.scale), np.maximum(end, self.scale))
        return self.shape * delta + (
            softplus_remainder(self._log_power(start))
            - softplus_remainder(self._log_power(end))
        )
