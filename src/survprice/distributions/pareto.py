"""Constant elasticity above a minimum price."""

from dataclasses import dataclass

import numpy as np

from ._base import Array, Distribution, log_relative, positive


@dataclass(frozen=True)
class Pareto(Distribution):
    """Evaluate a power law above the minimum willingness to pay.

    Parameters
    ----------
    shape : float
        Positive finite magnitude of elasticity in the power-law region.
    minimum : float
        Positive finite price below which demand is constant. At this
        threshold hazard and elasticity use the right-hand derivative.
    """

    shape: float
    minimum: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", positive(self.shape, "shape"))
        object.__setattr__(self, "minimum", positive(self.minimum, "minimum"))

    def _log_survival(self, price: Array) -> Array:
        return -self.shape * log_relative(np.maximum(price, self.minimum), self.minimum)

    def _hazard(self, price: Array) -> Array:
        return np.divide(
            self.shape, price, out=np.zeros_like(price), where=price >= self.minimum
        )

    def _elasticity(self, price: Array) -> Array:
        return np.where(price >= self.minimum, -self.shape, 0.0)

    def _log_ratio(self, start: Array, end: Array) -> Array:
        return self.shape * log_relative(
            np.maximum(start, self.minimum), np.maximum(end, self.minimum)
        )
