"""Price models parameterized by a power of the scaled price."""

from dataclasses import dataclass

import numpy as np

from ._base import Array, Distribution, log_relative, positive


@dataclass(frozen=True)
class ShapeScale(Distribution):
    """Parameter domains and derivatives of (price / scale) ** shape."""

    shape: float
    scale: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", positive(self.shape, "shape"))
        object.__setattr__(self, "scale", positive(self.scale, "scale"))

    def _log_power(self, price: Array) -> Array:
        return self.shape * log_relative(price, self.scale)

    def _log_power_derivative(self, price: Array) -> Array:
        """Return log of the derivative, including its limit at price zero."""
        coefficient = np.log(self.shape) - np.log(self.scale)
        if self.shape == 1:
            return np.full_like(price, coefficient)
        return coefficient + (self.shape - 1) * log_relative(price, self.scale)
