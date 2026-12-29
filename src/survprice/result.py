"""Inspection and evaluation of an estimated relative survival curve."""

from __future__ import annotations

import warnings
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from . import _plotting
from ._bootstrap import Bootstrap, ConfidenceInterval, interval, revenue_change
from ._diagnostics import Notice
from ._fitting import Family
from .distributions import Uniform
from .distributions._base import Array, Result, _prices, _result, finite, positive, required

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
    _bootstrap: Bootstrap | None = field(default=None, repr=False, compare=False)

    _log_level: float = field(default=0.0, repr=False)
    _settings: dict[str, object] = field(default_factory=dict, repr=False)
    _notices: tuple[Notice, ...] = field(default=(), repr=False)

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
            **deepcopy(self._settings),
            "bootstrap_available": self._bootstrap is not None,
            "warnings": [notice.record() for notice in self._notices],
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

    def _interval(
        self,
        prices: Array,
        level: float,
        n: int,
        seed: int | None,
        reference: float | None = None,
    ) -> ConfidenceInterval:
        confidence = finite(level, "confidence_level")
        if confidence is None or not 0 < confidence < 1:
            raise ValueError("confidence_level must be strictly between 0 and 1.")
        if self._bootstrap is None:
            raise ValueError(
                "Bootstrap needs at least two independent rows or distinct periods at each "
                "eligible price. Use exact prices and pass observations before aggregation."
            )
        draws = self._bootstrap.draws(n, seed)
        return interval(draws, prices, confidence, n, reference, seed)

    def elasticity_interval(
        self,
        price: ArrayLike,
        *,
        confidence_level: float = 0.95,
        n_bootstrap: int = 1000,
        random_state: int | None = None,
    ) -> ConfidenceInterval:
        """Estimate a pointwise percentile interval for elasticity.

        Parameters
        ----------
        price : array_like
            One or more nonnegative prices with defined point elasticity.
        confidence_level : float, optional
            Coverage level strictly between zero and one. Default 0.95.
        n_bootstrap : int, optional
            Number of within-price resamples. Default 1000, minimum 2.
        random_state : int, optional
            Nonnegative seed. Plots reuse draws for the same count and seed.

        Returns
        -------
        ConfidenceInterval
            Bounds shaped like price and refit metadata. Fewer than 90%
            supported draws give NaN at that price or ValueError if no
            price qualifies. Each eligible price needs independent repeats.
        """
        p = _prices(price)
        if not p.size:
            raise ValueError("Supply at least one price for an interval.")
        self._check(p)
        self.distribution.elasticity(p)
        return self._interval(p, confidence_level, n_bootstrap, random_state)

    def _revenue_reference(self, price: float, name: str) -> float:
        reference = positive(price, name)
        low, high = self.price_range
        if reference is None or not low <= reference <= high:
            raise ValueError(f"{name} must be inside the fitted price range.")
        if isinstance(self.distribution, Uniform) and reference >= required(
            self.distribution.upper
        ):
            raise ValueError(f"{name} must be below the Uniform cutoff.")
        return reference

    def revenue_change(self, from_price: float, to_price: ArrayLike) -> Result:
        """Return the percent change in expected revenue at equal exposure.

        Parameters
        ----------
        from_price : float
            Positive starting price in the fitted range with positive demand.
        to_price : array_like
            One or more nonnegative destination prices.

        Returns
        -------
        float or ndarray
            Percentage change in price times demand. A value of -5 means a
            five percent decrease. A zero destination price gives -100.
        """
        base = self._revenue_reference(from_price, "from_price")
        p = _prices(to_price, "to_price")
        self._check(p)
        return _result(revenue_change(self.distribution, p, base))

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

    def plot(
        self,
        *,
        confidence_level: float | None = None,
        n_bootstrap: int = 1000,
        random_state: int | None = None,
        reference_price: float | None = None,
    ) -> Figure:
        """Show relative demand, elasticity and exposure in a Matplotlib figure.

        Parameters
        ----------
        confidence_level : float, optional
            Draw pointwise percentile bands for elasticity and any revenue
            change. Use a value between zero and one. Omit to skip resampling.
            Each eligible price needs repeated independent rows or periods.
        n_bootstrap : int, optional
            Number of within-price resamples. Default 1000, minimum 2.
        random_state : int, optional
            Nonnegative seed. The most recent set of draws is reused for
            the same count and seed, including when the seed is omitted.
        reference_price : float, optional
            Add a fourth panel showing percent change in expected revenue.
            Supply a positive price in the fitted range with positive demand.
        """
        return _plotting.overview(
            self, confidence_level, n_bootstrap, random_state, reference_price
        )

    def plot_survival(self, *, ax: Axes | None = None) -> Axes:
        """Show observed, isotonic and fitted demand on one relative scale."""
        return _plotting.panel(self, "survival", ax)

    def plot_elasticity(
        self,
        *,
        ax: Axes | None = None,
        confidence_level: float | None = None,
        n_bootstrap: int = 1000,
        random_state: int | None = None,
    ) -> Axes:
        """Plot point elasticity with the same optional bootstrap band as plot()."""
        bands = _plotting.bands(self, confidence_level, n_bootstrap, random_state, None)
        return _plotting.panel(self, "elasticity", ax, band=bands.get("elasticity"))

    def plot_hazard(self, *, ax: Axes | None = None) -> Axes:
        """Plot the fitted hazard per price unit on new or supplied axes."""
        return _plotting.panel(self, "hazard", ax)

    def plot_exposure(self, *, ax: Axes | None = None) -> Axes:
        """Show exposure by price bin on new or supplied axes."""
        return _plotting.panel(self, "exposure", ax)
