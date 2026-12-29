"""Within-price resampling and pointwise percentile intervals for a fixed design."""

from dataclasses import dataclass, field
from math import ceil

import numpy as np

from ._fitting import FLOOR, Family, fit_curve, pooled_survival
from ._poisson import fit_poisson
from .distributions import Uniform
from .distributions._base import Array, Result, _result, log_relative, required


def revenue_change(model: Family, prices: Array, reference: float) -> Array:
    """Percent change in price times demand at equal exposure."""
    with np.errstate(over="raise", invalid="raise"):
        log_ratio = model._log_ratio(np.asarray(reference), prices)
        return 100 * np.expm1(log_relative(prices, reference) + log_ratio)


@dataclass(frozen=True)
class ConfidenceInterval:
    """Pointwise percentile bounds with the original price shape.

    Scalar inputs yield floats. Successful counts refits across the full
    design. Bounds may be missing at individual prices with limited support.
    """

    lower: Result
    upper: Result
    confidence_level: float
    successful: int
    attempts: int
    random_state: int | None


@dataclass
class Bootstrap:
    """Keep the original family specification and only the most recent set of draws."""

    family: Family
    prices: Array
    units: tuple[Array, ...]
    poisson: bool
    monotonic: bool
    _cache: tuple[int, int | None, tuple[Family, ...]] | None = field(default=None, init=False)

    def _refit(self, rng: np.random.Generator) -> Family:
        totals = np.empty((len(self.units), 2))
        for i, group in enumerate(self.units):
            selected = rng.integers(len(group), size=len(group))
            totals[i] = group[selected].sum(axis=0)
        counts, exposure = totals.T
        if self.poisson:
            return fit_poisson(self.family, self.prices, counts, exposure).distribution

        demand = counts / exposure
        survival = demand / np.max(demand)
        if self.monotonic:
            survival = pooled_survival(survival, exposure, FLOOR)
        target = np.log(np.maximum(survival, FLOOR))
        return fit_curve(self.family, self.prices, target, exposure)[0]

    def draws(self, n: int, seed: int | None) -> tuple[Family, ...]:
        """Refit once per draw, sharing each model across prices and metrics."""
        if not isinstance(n, int) or isinstance(n, bool) or n < 2:
            raise ValueError("n_bootstrap must be an integer of at least 2.")
        if seed is not None and (
            isinstance(seed, bool) or not isinstance(seed, int) or seed < 0
        ):
            raise ValueError("random_state must be a nonnegative integer or None.")
        if self._cache is not None and self._cache[:2] == (n, seed):
            return self._cache[2]
        rng = np.random.default_rng(seed)
        fitted = []
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            for _ in range(n):
                try:
                    fitted.append(self._refit(rng))
                except (ValueError, FloatingPointError, OverflowError, np.linalg.LinAlgError):
                    continue
        if len(fitted) < ceil(0.9 * n):
            raise ValueError(
                f"Only {len(fitted)} of {n} bootstrap fits succeeded. At least 90% must "
                "succeed. Check price coverage or collect more independent observations."
            )
        models = tuple(fitted)
        self._cache = n, seed, models
        return models


def interval(
    models: tuple[Family, ...],
    prices: Array,
    level: float,
    attempts: int,
    reference: float | None = None,
    random_state: int | None = None,
) -> ConfidenceInterval:
    """Evaluate point elasticity or relative revenue within each successful refit."""
    shape = prices.shape
    prices = prices.ravel()
    values = np.full((len(models), len(prices)), np.nan)
    for row, model in zip(values, models, strict=True):
        try:
            if reference is not None:
                row[:] = revenue_change(model, prices, reference)
            elif isinstance(model, Uniform):
                supported = prices < required(model.upper)
                row[supported] = model.elasticity(prices[supported])
            else:
                row[:] = model.elasticity(prices)
        except (FloatingPointError, OverflowError, ValueError):
            continue
    values[~np.isfinite(values)] = np.nan
    counts = np.sum(~np.isnan(values), axis=0)
    valid = counts >= ceil(0.9 * attempts)
    if not valid.any():
        raise ValueError(
            "Fewer than 90% of bootstrap draws support this price range or reference."
        )
    bounds = np.full((2, len(prices)), np.nan)
    tail = (1 - level) / 2
    bounds[:, valid] = np.nanquantile(values[:, valid], [tail, 1 - tail], axis=0)
    return ConfidenceInterval(
        _result(bounds[0].reshape(shape)),
        _result(bounds[1].reshape(shape)),
        level,
        len(models),
        attempts,
        random_state,
    )
