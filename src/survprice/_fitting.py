"""Weighted log-survival fits with an unconstrained demand scale."""

from dataclasses import asdict, replace

import numpy as np
from scipy.optimize import isotonic_regression, least_squares

from .distributions import Exponential, Logistic, LogLogistic, Pareto, Uniform, Weibull
from .distributions._base import Array, log_relative, required

Family = Exponential | Logistic | LogLogistic | Pareto | Uniform | Weibull
FLOOR = 1e-6


def pooled_survival(values: Array, exposure: Array, floor: float) -> Array:
    """Project relative demand onto a nonincreasing curve with exposure weights."""
    pooled = isotonic_regression(values, weights=exposure, increasing=False)
    return np.clip(pooled.x, floor, 1)


def _center(values: Array, weights: Array) -> Array:
    return values - np.average(values, weights=weights)


def _negative_slope(x: Array, y: Array, weights: Array) -> float:
    span = float(np.ptp(x))
    if span == 0:
        raise ValueError("The chosen minimum leaves no prices in the Pareto tail.")
    centered = _center((x - x[0]) / span, weights)
    slope = np.sum(weights * centered * _center(y, weights)) / np.sum(weights * centered**2)
    if slope >= 0:
        raise ValueError("The observed slope does not identify a decreasing curve.")
    return -float(slope) / span


def log_level(model: Family, prices: Array, target: Array, exposure: Array) -> float:
    """Log fitted relative demand at the lowest eligible price."""
    log_ratio = model._log_ratio(prices[:1], prices)
    return float(np.average(target - log_ratio, weights=exposure / np.max(exposure)))


def relative_demand(model: Family, anchor: float, level: float, prices: Array) -> Array:
    """Fitted rate in units of peak observed demand, preserving the intercept."""
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        return np.exp(level + model._log_ratio(np.asarray(anchor), prices))


def _residuals(model: Family, prices: Array, y: Array, weights: Array) -> Array:
    # Remove the common log level before centering to preserve small tail differences.
    log_ratio = model._log_ratio(prices[:1], prices)
    return np.sqrt(weights) * _center(y - log_ratio, weights)


def _nonlinear(
    family: Uniform | Logistic | LogLogistic | Weibull,
    free: list[str],
    prices: Array,
    y: Array,
    weights: Array,
) -> Family:
    span = prices[-1] - prices[0]
    middle = prices[0] + span / 2

    def candidate(values: Array) -> Family:
        # Dimensionless steps keep the starting point invariant to the currency unit.
        params: dict[str, float] = {}
        for name, value in zip(free, values, strict=True):
            if name == "location":
                params[name] = middle + span * value
            elif name == "upper":
                params[name] = prices[-1] + span * np.exp(value)
            elif name == "scale":
                unit = span / 4 if isinstance(family, Logistic) else prices[-1]
                params[name] = unit * np.exp(value)
            else:
                params[name] = float(np.exp(value))
        return replace(family, **params)

    def errors(values: Array) -> Array:
        return _residuals(candidate(values), prices, y, weights)

    fit = least_squares(errors, np.zeros(len(free)), ftol=1e-12, xtol=1e-12, gtol=1e-12)
    if not fit.success or np.linalg.matrix_rank(fit.jac) < len(free):
        raise ValueError("Fit did not converge to identifiable parameters. Fix a parameter.")
    return candidate(fit.x)


def free_parameters(family: Family) -> list[str]:
    """The Pareto minimum stays fixed even when inferred from the lowest price."""
    return [
        name for name, value in asdict(family).items() if value is None and name != "minimum"
    ]


def fit_curve(family: Family, prices: Array, y: Array, exposure: Array) -> tuple[Family, float]:
    """Estimate omitted parameters and the weighted R² on the log scale."""
    if isinstance(family, Pareto) and family.minimum is None:
        family = replace(family, minimum=float(prices[0]))
    if isinstance(family, Uniform) and family.upper is not None and family.upper <= prices[-1]:
        raise ValueError("upper must exceed all eligible bin prices.")
    free = free_parameters(family)
    if len(prices) <= len(free):
        raise ValueError(f"Need at least {len(free) + 1} eligible bins for this fit.")
    if np.ptp(y) == 0:
        raise ValueError("Flat demand after smoothing cannot identify a decreasing curve.")
    weights = exposure / np.max(exposure)
    if not free:
        model = family
    elif isinstance(family, Exponential):
        model = Exponential(rate=_negative_slope(prices, y, weights))
    elif isinstance(family, Pareto):
        minimum = required(family.minimum)
        x = log_relative(np.maximum(prices, minimum), minimum)
        model = Pareto(shape=_negative_slope(x, y, weights), minimum=minimum)
    else:
        model = _nonlinear(family, free, prices, y, weights)

    residuals = _residuals(model, prices, y, weights)
    total = np.sum(weights * _center(y, weights) ** 2)
    return model, float(1 - np.sum(residuals**2) / total)
