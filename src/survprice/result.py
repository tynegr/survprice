"""Inspection and evaluation of an estimated relative survival curve."""

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from . import _plotting
from ._fitting import Family
from .distributions._base import Array, Result, _prices, _result

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


class ExtrapolationWarning(UserWarning):
    """The requested price lies outside the range used for fitting."""


@dataclass(frozen=True)
class Diagnostics:
    """Empirical diagnostics and method-specific fit statistics.

    Log least squares reports fit_r2. Poisson reports the full grouped
    log likelihood, deviance and AIC including the estimated demand scale.
    Statistics that do not apply to a method are None.
    """

    n_observations: int
    n_unique_prices: int
    n_valid_bins: int
    price_span: float | None
    monotonicity: float
    sign_consistency: float
    fit_r2: float | None
    method: Literal["log_ls", "poisson"] = "log_ls"
    log_likelihood: float | None = None
    deviance: float | None = None
    aic: float | None = None


@dataclass(frozen=True)
class PriceSurvivalResult:
    """A fitted model and its empirical, isotonic and fitted values by bin.

    Notes
    -----
    Survival is relative to the lowest bin mean. The eligible price range
    can be narrower when low-exposure rows are excluded from estimation.
    """

    distribution: Family
    curve: pd.DataFrame
    price_range: tuple[float, float]
    diagnostics: Diagnostics
    _reference: float

    @property
    def params(self) -> dict[str, float]:
        """Return the fitted and fixed parameter values in the original price unit."""
        return asdict(self.distribution)

    def summary(self) -> dict[str, object]:
        """Return model details and fit diagnostics suitable for JSON encoding."""
        return {
            "distribution": type(self.distribution).__name__,
            "params": self.params,
            "price_range": self.price_range,
            "reference_price": self._reference,
            "diagnostics": asdict(self.diagnostics),
        }

    def _check(self, *prices: Array) -> None:
        low, high = self.price_range
        if any(np.any((p < low) | (p > high)) for p in prices):
            warnings.warn(
                f"Price outside the fitted range [{low}, {high}]. "
                "Extrapolation depends on the distribution.",
                ExtrapolationWarning,
                stacklevel=3,
            )

    def log_survival(self, price: ArrayLike) -> Result:
        """Return natural log demand relative to the reference price."""
        p = _prices(price)
        self._check(p)
        with np.errstate(over="raise", invalid="raise"):
            return _result(self.distribution._log_ratio(np.asarray(self._reference), p))

    def survival(self, price: ArrayLike) -> Result:
        """Return demand relative to the lowest observed bin mean."""
        p = _prices(price)
        self._check(p)
        return self.distribution.demand_ratio(self._reference, p)

    def hazard(self, price: ArrayLike) -> Result:
        """Return the negative log-demand slope per unit of price."""
        p = _prices(price)
        self._check(p)
        return self.distribution.hazard(p)

    def elasticity(self, price: ArrayLike) -> Result:
        """Return point elasticity at one or more prices."""
        p = _prices(price)
        self._check(p)
        return self.distribution.elasticity(p)

    def demand_ratio(self, from_price: ArrayLike, to_price: ArrayLike) -> Result:
        """Return the demand multiplier for a finite price change."""
        start, end = _prices(from_price, "from_price"), _prices(to_price, "to_price")
        self._check(start, end)
        return self.distribution.demand_ratio(start, end)

    def arc_elasticity(self, from_price: ArrayLike, to_price: ArrayLike) -> Result:
        """Return symmetric midpoint elasticity between distinct prices."""
        start, end = _prices(from_price, "from_price"), _prices(to_price, "to_price")
        if np.any(start == end):
            raise ValueError("Arc elasticity requires distinct prices.")
        self._check(start, end)
        low, high = np.minimum(start, end), np.maximum(start, end)
        # tanh(log(r) / 2) equals (r - 1) / (r + 1), including the zero-demand limit.
        half_change = np.tanh(self.distribution._log_ratio(low, high) / 2)
        return _result(half_change * (1 + low / high) / ((high - low) / high))

    def plot(self) -> Figure:
        """Return a four-panel Matplotlib figure for the fitted price response."""
        return _plotting.overview(self)

    def plot_survival(self, *, ax: Axes | None = None) -> Axes:
        """Show observed, isotonic and fitted relative survival on new or supplied axes."""
        return _plotting.panel(self, "survival", ax)

    def plot_elasticity(self, *, ax: Axes | None = None) -> Axes:
        """Plot point elasticity and its unit threshold on new or supplied axes."""
        return _plotting.panel(self, "elasticity", ax)

    def plot_hazard(self, *, ax: Axes | None = None) -> Axes:
        """Plot the fitted hazard per price unit on new or supplied axes."""
        return _plotting.panel(self, "hazard", ax)

    def plot_exposure(self, *, ax: Axes | None = None) -> Axes:
        """Show exposure by price bin on new or supplied axes."""
        return _plotting.panel(self, "exposure", ax)
