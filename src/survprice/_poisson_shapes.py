"""Constrained Poisson profile likelihoods for two-parameter demand curves."""

from dataclasses import replace

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp

from .distributions import Logistic, LogLogistic, Weibull
from .distributions._base import Array, log_relative

Shape = Logistic | LogLogistic | Weibull
_FAILURE = "Poisson optimization did not identify finite parameters. Try fixing a parameter."
# Compare profile log likelihoods per sale, independent of the total volume.
_TOL = 1e-10


def _partial(model: Shape, p: Array, r: Array, t: Array, name: str) -> Shape:
    """Search one remaining parameter on a dimensionless scale."""
    log_t = np.log(t)
    unit = p[-1] - p[0] if isinstance(model, Logistic) else p[-1]

    def candidate(z: float) -> Shape:
        if name == "location":
            return Logistic(float(p[0] + unit * np.sinh(z)), model.scale)
        value = float(np.exp(z))
        return replace(model, **{name: value * unit if name == "scale" else value})

    def loss(z: float) -> float:
        try:
            weights = log_t + candidate(z)._log_ratio(p[:1], p)
            return float(logsumexp(weights) - r @ weights)
        except (FloatingPointError, ValueError):
            return np.inf

    # A fixed midpoint can produce multiple local minima. Refine the best
    # sampled bracket and check both limiting directions.
    grid = np.arange(-32.0, 33.0)
    scores = np.array([loss(z) for z in grid])
    i = int(np.argmin(scores))
    if i == 0 or i == len(grid) - 1:
        raise ValueError(_FAILURE)
    result = minimize_scalar(
        loss, bounds=(grid[i - 1], grid[i + 1]), method="bounded", options={"xatol": 1e-11}
    )
    if not result.success or result.fun >= min(scores[0], scores[-1]) - _TOL:
        raise ValueError(_FAILURE)
    return candidate(result.x)


def _boundary(
    r: Array, t: Array, last: int, x: Array, zero: bool, name: str
) -> tuple[float, str]:
    """Evaluate the constant, step, and simple-tail limits of a free shape."""
    prefix = t[: last + 1]
    mass = min(r[last], prefix[-1] / prefix.sum())
    q = np.append((1 - mass) * t[:last] / t[:last].sum(), mass)
    step = float(-r[: last + 1] @ np.log(q))
    # With a zero price, shape -> 0 separates zero from all positive prices.
    z = (np.arange(len(x)) > 0).astype(float) if zero else x
    log_t = np.log(t)

    def loss(k: float) -> float:
        weights = log_t - k * z
        return float(logsumexp(weights) - r @ weights)

    flat = loss(0.0)
    tail = minimize_scalar(loss, method="bounded", bounds=(0.0, 64.0))
    kind = "step at zero" if zero else f"{name} limit"
    if flat <= min(step, tail.fun) + _TOL:
        return flat, "flat curve"
    return min((step, "step"), (float(tail.fun), kind))


def _basis(x: Array, b: float, zero: bool) -> tuple[Array, Array]:
    """Return H and dH/db from the relative-demand coordinates in the guide."""
    if zero:
        h = np.zeros_like(x)
        h[1:] = np.exp(np.minimum(b * x[1:], 300.0))
        return h, h * x
    if b < 1e-5 and b * x[-1] < 1e-3:
        # Series at b=0 avoids cancellation in the derivative.
        t = x * (x - 1)
        return x + b * t / 2 + b * b * t * (2 * x - 1) / 12, t / 2 + b * t * (2 * x - 1) / 6
    denom = -np.expm1(-b)
    ratio = np.exp(np.minimum(b * (x - 1), 300.0))
    h = ratio * (-np.expm1(-b * x)) / denom
    return h, (ratio * x - h) / denom


def fit_shape(model: Shape, p: Array, r: Array, t: Array, last: int, free: list[str]) -> Shape:
    """Estimate free parameters using the exposure-weighted profile score."""
    if len(free) == 1:
        return _partial(model, p, r, t, free[0])
    sigmoid = not isinstance(model, Weibull)
    linear = isinstance(model, Logistic)
    zero = bool(not linear and p[0] == 0)
    if zero:
        x = np.zeros_like(p)
        x[1:] = log_relative(p[1:], p[last])
        span = 1.0
    else:
        g = p - p[0] if linear else log_relative(p, p[0])
        span = float(g[last])
        x = g / span
    log_t = np.log(t)

    def objective(z: Array) -> tuple[float, Array]:
        a, c = z
        b = a + c if sigmoid and not zero else c
        h, dh = _basis(x, b, zero)
        if sigmoid:
            odds = np.expm1(a)
            cost = np.log1p(odds * h)
            dc = odds * dh / (1 + odds * h)
            da = (1 + odds) * h / (1 + odds * h)
            if not zero:
                da += dc
        else:
            cost, da, dc = a * h, h, a * dh
        log_w = log_t - cost
        normalizer = logsumexp(log_w)
        diff = r - np.exp(log_w - normalizer)
        return float(normalizer + r @ cost - r @ log_t), np.array([diff @ da, diff @ dc])

    # Distinct starts cover shallow responses and steep drops. The fit must
    # beat the independently evaluated limits and be stationary in the interior.
    trials = [
        minimize(
            objective,
            start,
            jac=True,
            method="L-BFGS-B",
            bounds=((0.0, 48.0), (0.0, 512.0)),
            options={"ftol": 5e-15, "gtol": 1e-10, "maxiter": 300, "maxls": 40},
        )
        for start in ((1.5, 0.15), (1.0, 6.0), (0.05, 4.0), (0.05, 12.0), (1.0, 32.0))
    ]
    lowest = min(fit.fun for fit in trials)
    # A line search can stall at machine precision while another start
    # converges to the same optimum. Require a converged, equally good fit.
    converged = [fit for fit in trials if fit.success and fit.fun <= lowest + _TOL]
    if not converged:
        raise ValueError(_FAILURE)
    best = min(converged, key=lambda fit: fit.fun)
    boundary, kind = _boundary(r, t, last, x, zero, "Exponential" if linear else "Pareto")
    if best.fun >= boundary - _TOL:
        raise ValueError(f"Poisson fit approaches the {kind}. No finite parameters identified.")
    a, c = best.x
    if not 0 < a < 48 or not 0 < c < 512 or np.max(np.abs(best.jac)) > 2e-6:
        raise ValueError(_FAILURE)
    # Convert the curve's log drop a and curvature c back to native units.
    b = a + c if sigmoid and not zero else c
    v = np.log(np.expm1(a) if sigmoid else a)
    if not zero:
        v -= np.log(-np.expm1(-c))
    if linear:
        scale = span / b
        return Logistic(float(p[last] - v * scale), float(scale))
    shape = b / span
    log_scale = np.log(p[last]) - v / shape
    limits = np.finfo(float)
    if not np.log(limits.tiny) <= log_scale < np.log(limits.max):
        raise ValueError("Poisson scale is outside numerical range. Try fixing the shape.")
    scale = np.exp(log_scale)
    return type(model)(shape=float(shape), scale=float(scale))
