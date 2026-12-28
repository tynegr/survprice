"""Price models parameterized by a power of the scaled price."""

from dataclasses import dataclass

import numpy as np

from ._base import Array, Distribution, log_relative, positive, required


@dataclass(frozen=True)
class ShapeScale(Distribution):
    """Parameter domains and derivatives of (price / scale) ** shape."""

    shape: float | None = None
    scale: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", positive(self.shape, "shape"))
        object.__setattr__(self, "scale", positive(self.scale, "scale"))

    def _log_power(self, price: Array) -> Array:
        return required(self.shape) * log_relative(price, required(self.scale))

    def _log_power_derivative(self, price: Array) -> Array:
        """Return log of the derivative, including its limit at price zero."""
        scale = required(self.scale)
        shape = required(self.shape)
        coefficient = np.log(shape) - np.log(scale)
        if shape == 1:
            return np.full_like(price, coefficient)
        return coefficient + (shape - 1) * log_relative(price, scale)
