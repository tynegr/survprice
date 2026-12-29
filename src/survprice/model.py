"""Public interface for estimating a price response from historical sales."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ._empirical import FLOOR, Binning, empirical_curve, observations
from ._fitting import Family, fit_curve
from .distributions import Exponential, Uniform
from .distributions._base import Array, positive, required
from .result import Diagnostics, PriceSurvivalResult


@dataclass(frozen=True, kw_only=True)
class PriceSurvival:
    """Estimate a relative survival curve for one product.

    Parameters
    ----------
    distribution : distribution instance, optional
        Estimate omitted parameters. Supplied values stay fixed. The default
        estimates an exponential rate. Pareto fixes its omitted minimum at
        the lowest eligible price.
    binning : {"exact", "auto", "quantile", "uniform"}, optional
        Default "exact" keeps one bin per price rounded to two decimals.
        "auto" switches to row quantiles above n_bins distinct rounded
        prices. "quantile" targets equal row counts and "uniform" uses
        equal price intervals.
    n_bins : int, optional
        Target bin count for grouped prices and the threshold for "auto".
        Default 8. Does not limit the number of bins in "exact" mode.
    monotonic : bool, optional
        Apply exposure-weighted decreasing isotonic regression by default.
    min_exposure : float, optional
        Minimum exposure per eligible bin. Default 2.
    """

    distribution: Family = field(default_factory=Exponential)
    binning: Binning = "exact"
    n_bins: int = 8
    monotonic: bool = True
    min_exposure: float = 2

    def __post_init__(self) -> None:
        if not isinstance(self.distribution, Family):
            raise ValueError("distribution must be a SurvPrice distribution instance.")
        if self.binning not in ("auto", "exact", "quantile", "uniform"):
            raise ValueError("binning must be auto, exact, quantile or uniform.")
        if not isinstance(self.n_bins, int) or self.n_bins < 2:
            raise ValueError("n_bins must be an integer of at least two.")
        if not isinstance(self.monotonic, bool):
            raise ValueError("monotonic must be a boolean.")
        required(positive(self.min_exposure, "min_exposure"))

    def fit(
        self,
        data: pd.DataFrame,
        *,
        price: str,
        quantity: str,
        time: str | None = None,
        exposure: str | None = None,
    ) -> PriceSurvivalResult:
        """Estimate demand sensitivity from a sales table without changing it.

        Parameters
        ----------
        data : pandas.DataFrame
            Comparable sales observations for a single product.
        price, quantity : str
            Columns of nonnegative prices and units sold per row.
        time : str, optional
            Count distinct period labels within each bin.
        exposure : str, optional
            Sum positive exposure per bin. Mutually exclusive with time.
            With neither column specified, each row counts as one unit.

        Returns
        -------
        PriceSurvivalResult
            Relative survival, fitted parameters, per-bin values and diagnostics.
        """
        prepared = self._prepare(data, price, quantity, time, exposure)
        return prepared.fit(self.distribution)

    def _prepare(
        self,
        data: pd.DataFrame,
        price: str,
        quantity: str,
        time: str | None,
        exposure: str | None,
    ) -> "_PreparedCurve":
        rows = observations(data, price, quantity, time, exposure)
        curve = empirical_curve(
            rows,
            count_periods=time is not None,
            binning=self.binning,
            n_bins=self.n_bins,
            min_exposure=self.min_exposure,
            monotonic=self.monotonic,
        )
        eligible = curve.loc[curve["is_valid"]]
        prices = eligible["price"].to_numpy()
        target = "isotonic_survival" if self.monotonic else "empirical_survival"
        y = np.log(np.maximum(eligible[target].to_numpy(), FLOOR))
        return _PreparedCurve(
            curve=curve,
            prices=prices,
            log_target=y,
            exposure=eligible["exposure"].to_numpy(),
            n_observations=len(rows),
            n_unique_prices=int(rows["price"].round(2).nunique()),
        )


@dataclass(frozen=True)
class _PreparedCurve:
    """Shared observations and log-scale target for one or more fits."""

    curve: pd.DataFrame
    prices: Array
    log_target: Array
    exposure: Array
    n_observations: int
    n_unique_prices: int

    def fit(self, family: Family) -> PriceSurvivalResult:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            fitted, r2 = fit_curve(family, self.prices, self.log_target, self.exposure)

        curve = self.curve.copy()
        all_prices = curve["price"].to_numpy()
        reference = float(all_prices[0])
        curve["fitted_survival"] = fitted.demand_ratio(reference, all_prices)
        supported = np.ones(len(curve), dtype=bool)
        if isinstance(fitted, Uniform):
            supported = all_prices < required(fitted.upper)
        curve["elasticity"] = np.nan
        curve.loc[supported, "elasticity"] = fitted.elasticity(all_prices[supported])

        low, high = float(self.prices[0]), float(self.prices[-1])
        changes = np.diff(curve.loc[curve["is_valid"], "empirical_survival"].to_numpy())
        diagnostics = Diagnostics(
            n_observations=self.n_observations,
            n_unique_prices=self.n_unique_prices,
            n_valid_bins=len(self.prices),
            price_span=high / low - 1 if low else None,
            monotonicity=float(1 - np.maximum(changes, 0).sum() / np.abs(changes).sum()),
            sign_consistency=float(np.mean(changes < 0)),
            fit_r2=r2,
        )
        return PriceSurvivalResult(fitted, curve, (low, high), diagnostics, reference)
