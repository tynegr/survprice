"""Compare survival models on one exposure-weighted sales history."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from . import _plotting
from ._diagnostics import emit
from ._empirical import Binning
from ._fitting import Family, free_parameters
from .distributions import Exponential, Logistic, LogLogistic, Pareto, Uniform, Weibull
from .distributions._base import Result, finite, required
from .model import Method, PriceSurvival
from .result import PriceSurvivalResult

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


_DEFAULTS = (Uniform(), Exponential(), Pareto(), Logistic(), Weibull(), LogLogistic())


@dataclass(frozen=True)
class DistributionComparison:
    """Individual fits and failures keyed by distribution name in request order.

    Attributes
    ----------
    results : dict
        Successful fits, including each model's independent curve table.
    errors : dict
        Error messages for distributions that could not be fitted.
    """

    results: dict[str, PriceSurvivalResult]
    errors: dict[str, str]
    _free_counts: dict[str, int]

    def elasticity(self, price: ArrayLike) -> dict[str, Result]:
        """Return point elasticities by successful family, preserving the price shape."""
        return {name: result.elasticity(price) for name, result in self.results.items()}

    def summary(self, price: float | None = None) -> pd.DataFrame:
        """Return one row per requested family, optionally evaluated at a scalar price.

        The parameter count excludes fixed values and the free demand intercept.
        Log fits report weighted R². Poisson fits report log likelihood,
        deviance and AIC. The latter counts the demand scale too.
        Failed fits have a reason in the error column and no estimated values.
        """
        price = finite(price, "price")
        poisson = next(iter(self.results.values())).diagnostics.method == "poisson"
        rows = []
        for name, count in self._free_counts.items():
            fit = self.results.get(name)
            row: dict[str, object] = {
                "distribution": name,
                "n_free_params": count,
                "fit_r2": fit.diagnostics.fit_r2 if fit else None,
                "params": fit.params if fit else None,
                "error": self.errors.get(name),
            }
            if poisson:
                row.update(
                    method="poisson",
                    log_likelihood=fit.diagnostics.log_likelihood if fit else None,
                    deviance=fit.diagnostics.deviance if fit else None,
                    aic=fit.diagnostics.aic if fit else None,
                )
            if price is not None:
                row["price"] = price
                if (
                    poisson
                    and fit
                    and isinstance(fit.distribution, Uniform)
                    and price >= required(fit.distribution.upper)
                ):
                    row["elasticity"] = None
                    row["error"] = "Elasticity is undefined at or above the Uniform cutoff."
                else:
                    row["elasticity"] = fit.elasticity(price) if fit else None
            rows.append(row)
        return pd.DataFrame(rows).set_index("distribution")

    def plot(self) -> Figure:
        """Return a Matplotlib figure comparing relative demand and point elasticity."""
        return _plotting.comparison_overview(self)

    def plot_survival(self, *, ax: Axes | None = None) -> Axes:
        """Compare fitted relative demand on new or supplied axes."""
        return _plotting.comparison_panel(self, "survival", ax)

    def plot_elasticity(self, *, ax: Axes | None = None) -> Axes:
        """Compare point elasticity on new or supplied axes."""
        return _plotting.comparison_panel(self, "elasticity", ax)


def compare_distributions(
    data: pd.DataFrame,
    *,
    price: str,
    quantity: str,
    time: str | None = None,
    exposure: str | None = None,
    distributions: Sequence[Family] | None = None,
    binning: Binning = "exact",
    n_bins: int = 8,
    method: Method = "log_ls",
    monotonic: bool | None = None,
    min_exposure: float | None = None,
) -> DistributionComparison:
    """Fit multiple families to a common empirical price curve.

    Parameters
    ----------
    data : pandas.DataFrame
        Sales of one product under comparable conditions.
    price, quantity : str
        Columns of prices and total units sold.
    time, exposure : str, optional
        Count distinct periods or sum explicit exposures per bin. Omit both
        to count rows, as in PriceSurvival.fit.
    distributions : sequence of distribution instances, optional
        By default fit all six families. Supply each family at most once.
        Any supplied parameter remains fixed.
    binning : {"exact", "auto", "quantile", "uniform"}, optional
        Default "exact" keeps one bin per price rounded to two decimals.
        Use "auto" to switch to quantiles above n_bins distinct rounded prices.
    method : {"log_ls", "poisson"}, optional
        Fit log demand or use the Poisson likelihood of the same eligible counts.
    n_bins, monotonic, min_exposure
        Shared preprocessing options with the same defaults as PriceSurvival.

    Returns
    -------
    DistributionComparison
        Successful results and per-family errors in the requested order.

    Raises
    ------
    ValueError
        If shared inputs are invalid or no distribution can be fitted.
    """
    candidates = _DEFAULTS if distributions is None else distributions
    families: dict[str, Family] = {}
    for family in candidates:
        if not isinstance(family, Family):
            raise ValueError("Expected a SurvPrice distribution instance.")
        name = (
            "log_logistic" if isinstance(family, LogLogistic) else type(family).__name__.lower()
        )
        if name in families:
            raise ValueError(f"Supply each distribution only once. Found duplicate {name}.")
        families[name] = family
    if not families:
        raise ValueError("Supply at least one distribution.")

    estimator = PriceSurvival(
        binning=binning,
        n_bins=n_bins,
        method=method,
        monotonic=monotonic,
        min_exposure=min_exposure,
    )
    prepared = estimator._prepare(data, price, quantity, time, exposure)
    results = {}
    errors = {}
    for name, family in families.items():
        try:
            results[name] = prepared.fit(family)
        except (ValueError, FloatingPointError, OverflowError, np.linalg.LinAlgError) as exc:
            errors[name] = str(exc)
    if not results:
        reasons = ". ".join(f"{name}: {reason}" for name, reason in errors.items())
        raise ValueError(f"No distribution could be fitted. {reasons}")
    emit(notice for result in results.values() for notice in result._notices)
    counts = {name: len(free_parameters(family)) for name, family in families.items()}
    return DistributionComparison(results, errors, counts)
