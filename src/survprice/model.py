"""Public interface for estimating a price response from historical sales."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ._empirical import FLOOR, Binning, empirical_curve, observations
from ._fitting import Family, fit_curve
from .distributions import Exponential, Uniform
from .distributions._base import positive, required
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
    binning : {"auto", "exact", "quantile", "uniform"}, optional
        Auto groups prices rounded to two decimals when they fit within
        n_bins, otherwise it uses quantiles.
    n_bins : int, optional
        Target bin count for quantile or equal-width grouping. Default 8.
    monotonic : bool, optional
        Apply exposure-weighted decreasing isotonic regression by default.
    min_exposure : float, optional
        Minimum exposure per eligible bin. Default 2.
    """

    distribution: Family = field(default_factory=Exponential)
    binning: Binning = "auto"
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
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            fitted, r2 = fit_curve(
                self.distribution, prices, y, eligible["exposure"].to_numpy()
            )

        all_prices = curve["price"].to_numpy()
        reference = float(all_prices[0])
        curve["fitted_survival"] = fitted.demand_ratio(reference, all_prices)
        supported = np.ones(len(curve), dtype=bool)
        if isinstance(fitted, Uniform):
            supported = all_prices < required(fitted.upper)
        curve["elasticity"] = np.nan
        curve.loc[supported, "elasticity"] = fitted.elasticity(all_prices[supported])

        changes = np.diff(eligible["empirical_survival"].to_numpy())
        low, high = float(prices[0]), float(prices[-1])
        diagnostics = Diagnostics(
            n_observations=len(rows),
            n_unique_prices=int(rows["price"].round(2).nunique()),
            n_valid_bins=len(eligible),
            price_span=high / low - 1 if low else None,
            monotonicity=float(1 - np.maximum(changes, 0).sum() / np.abs(changes).sum()),
            sign_consistency=float(np.mean(changes < 0)),
            fit_r2=r2,
        )
        return PriceSurvivalResult(fitted, curve, (low, high), diagnostics, reference)
