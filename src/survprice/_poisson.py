"""Profile the Poisson demand scale out of a fit to exposed price bins."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import brentq
from scipy.special import gammaln, logsumexp, xlogy

from ._fitting import Family, free_parameters
from ._poisson_shapes import fit_shape
from .distributions import Exponential, Pareto, Uniform
from .distributions._base import Array, log_relative, required


@dataclass(frozen=True)
class PoissonFit:
    distribution: Family
    log_likelihood: float
    deviance: float
    aic: float
    log_rate_at_first_price: float


def _slope(x: Array, shares: Array, exposure: Array) -> float:
    """Match the exposure-adjusted predictor mean with the observed sales mean."""
    span = x[-1] - x[0]
    if span == 0:
        raise ValueError("The chosen minimum leaves no prices in the Pareto tail.")
    z = (x - x[0]) / span
    mean = shares @ z
    if mean == 0:
        raise ValueError("Sales only at the minimum predictor imply an infinite slope.")

    def score(rate: float) -> float:
        return float((exposure * np.exp(-rate * z)) @ (z - mean))

    if score(0) <= 1e-14 * exposure.sum():
        raise ValueError("The Poisson optimum is flat. No decreasing slope is identified.")
    high = 1.0
    while score(high) > 0:
        high *= 2
    return float(brentq(score, 0, high, xtol=1e-14) / span)


def _uniform(prices: Array, shares: Array, exposure: Array, last: int) -> Uniform:
    """Solve the concave problem on each possible prefix with positive demand."""
    span = prices[-1] - prices[0]
    x = (prices - prices[0]) / span
    means = np.cumsum(x * exposure) / np.cumsum(exposure)
    # As the cutoff increases, newly exposed bins can only decrease the
    # derivative w.r.t. the cutoff. Stop at the first interior solution or kink.
    for end in range(last, len(x)):
        center = means[end]
        delta = x[: last + 1] - center
        lower = 1 / (x[end + 1] - center) if end + 1 < len(x) else 0.0
        upper = 1 / (x[end] - center)

        def score(k: float, delta: Array = delta) -> float:
            return float(shares[: last + 1] @ (delta / (1 - k * delta)))

        # A true zero score can round just below zero. In the last
        # interval this would give k = 0, the infinite-cutoff limit.
        if score(lower) >= -1e-14:
            continue
        if end > last and score(upper) <= 1e-14:
            return Uniform(float(prices[end]))
        # The last sale must lie strictly inside the support.
        right = upper if end > last else upper * (1 - 1e-14)
        k = brentq(score, lower, right, xtol=1e-14)
        return Uniform(float(prices[0] + span * (center + 1 / k)))
    raise ValueError("The Uniform optimum is flat. No finite upper price is identified.")


def fit_poisson(family: Family, prices: Array, counts: Array, exposure: Array) -> PoissonFit:
    """Fit an exposed count model and evaluate the full grouped Poisson likelihood."""
    if isinstance(family, Pareto) and family.minimum is None:
        family = replace(family, minimum=float(prices[0]))
    free = free_parameters(family)
    if len(prices) <= len(free):
        raise ValueError(f"Need at least {len(free) + 1} eligible bins for this fit.")
    total = counts.sum()
    if total == 0:
        raise ValueError("Poisson estimation needs positive sales in the eligible bins.")
    if np.ptp(counts / exposure) == 0:
        raise ValueError("Flat demand cannot identify a decreasing curve.")
    shares = counts / total
    last = int(np.flatnonzero(counts)[-1])
    if free:
        if last == 0:
            raise ValueError("Sales only at the lowest price cannot identify a finite decline.")
        if isinstance(family, Exponential):
            family = Exponential(_slope(prices, shares, exposure))
        elif isinstance(family, Pareto):
            minimum = required(family.minimum)
            x = log_relative(np.maximum(prices, minimum), minimum)
            family = Pareto(_slope(x, shares, exposure), minimum)
        elif isinstance(family, Uniform):
            family = _uniform(prices, shares, exposure, last)
        else:
            family = fit_shape(family, prices, shares, exposure, last, free)

    weights = np.log(exposure) + family._log_ratio(prices[:1], prices)
    normalizer = logsumexp(weights)
    log_rate = float(np.log(total) - normalizer)
    log_mean = np.log(total) + weights - normalizer
    # Keep log means for positive counts even if exp(log_mean) underflows.
    positive = counts > 0
    y = counts[positive]
    observed = log_mean[positive]
    if not np.all(np.isfinite(observed)):
        raise ValueError("Positive counts require positive demand. Check the upper price.")
    half_deviance = float(np.sum(y * (np.log(y) - observed)))
    saturated = float(np.sum(xlogy(y, y) - y - gammaln(y + 1)))
    deviance = 2 * max(0.0, half_deviance)
    likelihood = saturated - deviance / 2
    # The profiled rate counts as one estimated parameter in every family.
    return PoissonFit(family, likelihood, deviance, 2 * (len(free) + 1 - likelihood), log_rate)
