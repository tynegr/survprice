"""Linear demand with a finite upper price."""

from dataclasses import dataclass

import numpy as np

from ._base import Array, Distribution, positive, required


@dataclass(frozen=True)
class Uniform(Distribution):
    """Model willingness to pay uniformly distributed from zero to an upper price.

    Parameters
    ----------
    upper : float, optional
        Positive finite price at which demand reaches zero.

    Notes
    -----
    Hazard, elasticity and the starting price for a demand ratio require
    positive demand. At or above the upper price they raise ValueError.
    """

    upper: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "upper", positive(self.upper, "upper"))

    def _log_survival(self, price: Array) -> Array:
        upper = required(self.upper)
        bounded = np.minimum(price, upper)
        with np.errstate(divide="ignore"):
            return np.where(
                bounded < upper / 2,
                np.log1p(-bounded / upper),
                np.log((upper - bounded) / upper),
            )

    def _hazard(self, price: Array) -> Array:
        upper = required(self.upper)
        if np.any(price >= upper):
            raise ValueError("price must be below upper for hazard and elasticity.")
        return 1.0 / (upper - price)

    def _log_ratio(self, start: Array, end: Array) -> Array:
        if np.any(start >= required(self.upper)):
            raise ValueError("from_price must be below upper to have positive demand.")
        return super()._log_ratio(start, end)
