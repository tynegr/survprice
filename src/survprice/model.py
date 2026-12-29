"""Public interface for estimating a price response from historical sales."""

from dataclasses import asdict, dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from ._bootstrap import Bootstrap
from ._diagnostics import emit, fit_notices
from ._empirical import Binning, empirical_curve, observations
from ._fitting import FLOOR, Family, fit_curve, free_parameters, log_level, relative_demand
from ._poisson import fit_poisson
from .distributions import Exponential, Uniform
from .distributions._base import Array, positive, required
from .result import Diagnostics, PriceSurvivalResult

Method = Literal["log_ls", "poisson"]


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
    method : {"log_ls", "poisson"}, optional
        Fit log demand by weighted least squares (default) or integer counts
        by Poisson maximum likelihood with exposure.
    monotonic : bool, optional
        Use isotonic values as the log fit target (default for log_ls).
        Poisson uses raw counts and accepts only False or omission.
    min_exposure : float, optional
        Minimum exposure per bin. None (default) keeps all positive exposures.
    """

    distribution: Family = field(default_factory=Exponential)
    binning: Binning = "exact"
    n_bins: int = 8
    method: Method = "log_ls"
    monotonic: bool | None = None
    min_exposure: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.distribution, Family):
            raise ValueError("distribution must be a SurvPrice distribution instance.")
        if self.binning not in ("auto", "exact", "quantile", "uniform"):
            raise ValueError("binning must be auto, exact, quantile or uniform.")
        if not isinstance(self.n_bins, int) or self.n_bins < 2:
            raise ValueError("n_bins must be an integer of at least two.")
        if self.method not in ("log_ls", "poisson"):
            raise ValueError("method must be log_ls or poisson.")
        if self.monotonic is None:
            object.__setattr__(self, "monotonic", self.method == "log_ls")
        elif not isinstance(self.monotonic, bool):
            raise ValueError("monotonic must be a boolean.")
        if self.method == "poisson" and self.monotonic:
            raise ValueError("Poisson fits raw counts. Omit monotonic or set monotonic=False.")
        object.__setattr__(self, "min_exposure", positive(self.min_exposure, "min_exposure"))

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
        result = prepared.fit(self.distribution)
        emit(result._notices)
        return result

    def _prepare(
        self,
        data: pd.DataFrame,
        price: str,
        quantity: str,
        time: str | None,
        exposure: str | None,
    ) -> "_PreparedCurve":
        rows = observations(data, price, quantity, time, exposure)
        poisson = self.method == "poisson"
        if poisson and (rows["quantity"] % 1 != 0).any():
            raise ValueError("Poisson requires integer counts in every quantity row.")
        curve, units = empirical_curve(
            rows,
            count_periods=time is not None,
            binning=self.binning,
            n_bins=self.n_bins,
            min_exposure=self.min_exposure,
            monotonic=poisson or bool(self.monotonic),
            floor=0.0 if poisson else FLOOR,
        )
        eligible = curve.loc[curve["is_valid"]]
        prices = eligible["price"].to_numpy()
        if poisson:
            y = eligible["quantity"].to_numpy()
        else:
            target = "isotonic_survival" if self.monotonic else "empirical_survival"
            y = np.log(np.maximum(eligible[target].to_numpy(), FLOOR))
        return _PreparedCurve(
            curve=curve,
            units=units,
            monotonic=bool(self.monotonic),
            prices=prices,
            method=self.method,
            target=y,
            exposure=eligible["exposure"].to_numpy(),
            settings={
                "method": self.method,
                "monotonic": self.monotonic,
                "binning": self.binning,
                "n_bins": self.n_bins,
                "min_exposure": self.min_exposure,
                "columns": {
                    "price": price,
                    "quantity": quantity,
                    "time": time,
                    "exposure": exposure,
                },
                "excluded_prices": curve.loc[~curve["is_valid"], "price"].tolist(),
                "zero_sales_prices": eligible.loc[eligible["quantity"] == 0, "price"].tolist(),
                "log_floor": None if poisson else FLOOR,
            },
            n_observations=len(rows),
            n_unique_prices=int(rows["price"].round(2).nunique()),
        )


@dataclass(frozen=True)
class _PreparedCurve:
    """Shared observations and method-specific target for one or more fits."""

    curve: pd.DataFrame
    units: tuple[Array, ...] | None
    monotonic: bool
    prices: Array
    method: Method
    target: Array
    exposure: Array
    settings: dict[str, object]
    n_observations: int
    n_unique_prices: int

    def fit(self, family: Family) -> PriceSurvivalResult:
        poisson = None
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            if self.method == "poisson":
                poisson = fit_poisson(family, self.prices, self.target, self.exposure)
                fitted, r2 = poisson.distribution, None
            else:
                fitted, r2 = fit_curve(family, self.prices, self.target, self.exposure)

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
        if poisson is None:
            level = log_level(fitted, self.prices, self.target, self.exposure)
        else:
            peak = np.max(self.target / self.exposure)
            level = float(poisson.log_rate_at_first_price - np.log(peak))
        in_range = (all_prices >= low) & (all_prices <= high)
        curve["fitted_relative_demand"] = np.nan
        curve.loc[in_range, "fitted_relative_demand"] = relative_demand(
            fitted, low, level, all_prices[in_range]
        )
        empirical = curve.loc[curve["is_valid"], "empirical_survival"].to_numpy()
        changes = np.diff(empirical)
        diagnostics = Diagnostics(
            n_observations=self.n_observations,
            n_unique_prices=self.n_unique_prices,
            n_valid_bins=len(self.prices),
            price_span=high / low - 1 if low else None,
            monotonicity=float(1 - np.maximum(changes, 0).sum() / np.abs(changes).sum()),
            sign_consistency=float(np.mean(changes < 0)),
            fit_r2=r2,
            method=self.method,
            log_likelihood=poisson.log_likelihood if poisson else None,
            deviance=poisson.deviance if poisson else None,
            aic=poisson.aic if poisson else None,
        )
        bootstrap = None
        if self.units is not None:
            bootstrap = Bootstrap(
                family,
                self.prices,
                self.units,
                self.method == "poisson",
                self.monotonic,
            )
        free = free_parameters(family)
        supplied = {k: v for k, v in asdict(family).items() if v is not None}
        params = asdict(fitted)
        settings = {
            **self.settings,
            "fixed_params": supplied,
            "estimated_params": {k: params[k] for k in free},
            "derived_params": {
                k: v for k, v in params.items() if k not in free and k not in supplied
            },
        }
        notices = fit_notices(
            self.prices,
            empirical,
            self.exposure,
            self.target if poisson is None else None,
            self.monotonic,
            len(free),
        )
        return PriceSurvivalResult(
            fitted,
            curve,
            (low, high),
            diagnostics,
            reference,
            bootstrap,
            _log_level=level,
            _settings=settings,
            _notices=notices,
        )
