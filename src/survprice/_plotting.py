"""Matplotlib views of fitted results. Keep the optional backend out of estimation."""

from __future__ import annotations

from importlib.util import find_spec
from typing import TYPE_CHECKING, Literal

import numpy as np

from ._bootstrap import Band, interval, revenue_change
from ._fitting import relative_demand
from .distributions import Exponential, Logistic, LogLogistic, Pareto, Uniform, Weibull
from .distributions._base import Array, finite, positive, required

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    from .comparison import DistributionComparison
    from .result import PriceSurvivalResult

Metric = Literal["survival", "elasticity", "hazard", "exposure", "revenue"]
ComparisonMetric = Literal["survival", "elasticity"]

_INK = "#142D3C"
_MUTED = "#496172"
_ACCENT = "#007A74"
_AMBER = "#C2551C"
_GRID = "#DDE5E9"
_TITLES: dict[Metric, str] = {
    "survival": "Relative demand",
    "elasticity": "Point elasticity",
    "hazard": "Hazard per price unit",
    "exposure": "Exposure by price",
    "revenue": "Revenue change",
}
_STYLES: dict[type, tuple[str, str | tuple[int, tuple[float, ...]]]] = {
    Uniform: ("#3567AB", (0, (5, 2))),
    Exponential: ("#D45D20", (0, (1, 1.5))),
    Pareto: ("#77529B", (0, (5, 2, 1, 2))),
    Logistic: (_ACCENT, "-"),
    Weibull: ("#B73567", (0, (3, 1.5))),
    LogLogistic: ("#66530D", (0, (7, 2, 1, 2, 1, 2))),
}


def _pyplot():
    if find_spec("matplotlib") is None:
        raise ImportError(
            'Plotting requires Matplotlib. Install with pip install "survprice[plot]".'
        )
    import matplotlib.pyplot as plt

    return plt


def _axes(ax: Axes | None) -> Axes:
    if ax is None:
        _, ax = _pyplot().subplots(figsize=(7.5, 4.7), layout="constrained")
    return ax


def _note(ax: Axes, text: str, color: str = _MUTED) -> None:
    ax.text(1, 1.065, text, transform=ax.transAxes, ha="right", fontsize=9.5, color=color)


def _style(ax: Axes, metric: Metric, bins: Array) -> None:
    from matplotlib.ticker import AutoLocator, PercentFormatter

    ax.set_title(
        _TITLES[metric], color=_INK, fontsize=14, fontweight="bold", loc="left", pad=12
    )
    ax.set_xlabel("Price", labelpad=6, color=_MUTED, fontsize=10)
    ax.set_axisbelow(True)
    ax.grid(False)
    ax.grid(axis="y", color=_GRID, linewidth=0.8)
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.spines["bottom"].set_color("#BDCDD4")
    ax.tick_params(axis="both", colors=_MUTED, length=0, pad=6, labelsize=10)
    for axis in (ax.xaxis, ax.yaxis):
        locator = axis.get_major_locator()
        if isinstance(locator, AutoLocator):
            locator.set_params(nbins=6)
    if (
        isinstance(ax.xaxis.get_major_locator(), AutoLocator)
        and len(bins) <= 9
        and np.allclose(np.diff(bins), bins[1] - bins[0])
    ):
        ax.set_xticks(bins)
    if metric == "elasticity":
        ax.axhline(-1, color="#8F6450", linewidth=1.2, linestyle=(0, (3, 3)), zorder=1)
        _note(ax, "\N{MINUS SIGN}1   ·   Unit elasticity", "#804B32")
        ax.set_ylim(top=0)
    elif metric == "revenue":
        ax.axhline(0, color=_MUTED, linewidth=1.2, linestyle="--", zorder=1)
        ax.yaxis.set_major_formatter(PercentFormatter())
    else:
        ax.set_ylim(bottom=0)


def _prices(fit: PriceSurvivalResult, metric: Metric, reference: float | None = None) -> Array:
    low, high = fit.price_range
    prices = np.linspace(low, high, 401)
    if isinstance(fit.distribution, Pareto):
        threshold = required(fit.distribution.minimum)
        if low < threshold <= high:
            # Sample both one-sided limits so the derivative jumps at the true threshold.
            prices = np.unique(np.append(prices, [np.nextafter(threshold, low), threshold]))
    if isinstance(fit.distribution, Uniform) and metric in ("hazard", "elasticity"):
        prices = prices[prices < required(fit.distribution.upper)]
    if metric == "revenue":
        prices = np.unique(np.append(prices, required(reference)))
    return prices


def bands(
    fit: PriceSurvivalResult,
    level: float | None,
    n: int,
    seed: int | None,
    reference: float | None,
) -> dict[Metric, Band]:
    """Prepare both bands before creating or mutating any axes."""
    if level is None:
        return {}
    level = required(finite(level, "confidence_level"))
    if not 0 < level < 1:
        raise ValueError("confidence_level must be strictly between 0 and 1.")
    if fit._bootstrap is None:
        raise ValueError(
            "Bootstrap needs at least two independent rows or distinct periods at each "
            "eligible price. Use exact prices and pass observations before aggregation."
        )
    _pyplot()
    draws = fit._bootstrap.draws(n, seed)
    result: dict[Metric, Band] = {
        "elasticity": interval(draws, _prices(fit, "elasticity"), level, n)
    }
    if reference is not None:
        result["revenue"] = interval(
            draws, _prices(fit, "revenue", reference), level, n, reference
        )
    return result


def _line(
    ax: Axes,
    fit: PriceSurvivalResult,
    metric: Metric,
    *,
    compare: bool,
    reference: float | None = None,
    band: Band | None = None,
) -> Line2D:
    prices = _prices(fit, metric, reference)
    if metric == "revenue":
        base = required(reference)
        values = revenue_change(fit.distribution, prices, base)
        _note(ax, f"vs. price {base:g}")
        ax.axvline(base, color=_GRID, linewidth=1.2, zorder=1)
    elif metric == "survival":
        values = relative_demand(fit.distribution, fit.price_range[0], fit._log_level, prices)
    else:
        values = np.asarray(getattr(fit, metric)(prices))
    if band is not None:
        area = ax.fill_between(
            prices,
            band.lower,
            band.upper,
            color=_ACCENT,
            alpha=0.17,
            linewidth=0,
            label=f"{band.level * 100:g}% pointwise CI · "
            f"{band.successful}/{band.attempts} fits",
        )
        ax.legend(
            handles=[area], framealpha=0.95, edgecolor="none", labelcolor=_INK, fontsize=9
        )
    finite = np.isfinite(values)
    color, style = _STYLES[type(fit.distribution)] if compare else (_ACCENT, "-")
    (line,) = ax.plot(
        prices[finite],
        values[finite],
        label=type(fit.distribution).__name__,
        color=color,
        linestyle=style,
        linewidth=2.2 if compare else 2.7,
        solid_capstyle="round",
        dash_capstyle="round",
    )
    if not finite.all():
        _note(ax, "∞ at price 0", _AMBER)
        ax.set_xlim(left=0)
    return line


def _survival_points(ax: Axes, fit: PriceSurvivalResult) -> None:
    curve = fit.curve
    valid = curve["is_valid"]
    included = curve.loc[valid]
    if included["isotonic_survival"].notna().any():
        ax.step(
            included["price"],
            included["isotonic_survival"],
            where="mid",
            color=_AMBER,
            linewidth=1.65,
            label="Isotonic (diagnostic)"
            if fit.diagnostics.method == "poisson"
            else "Isotonic",
            zorder=1.8,
        )
    ax.scatter(
        included["price"],
        included["empirical_survival"],
        s=46,
        color=_INK,
        edgecolors="white",
        linewidths=1.2,
        label="Observed",
        zorder=3,
    )
    if not valid.all():
        excluded = curve.loc[~valid]
        ax.scatter(
            excluded["price"],
            excluded["empirical_survival"],
            s=42,
            facecolors="white",
            edgecolors=_MUTED,
            linewidths=1.5,
            label="Excluded",
            zorder=3,
        )
    ax.legend(
        framealpha=0.95,
        edgecolor="none",
        fontsize=9,
        labelcolor=_INK,
        handlelength=2.2,
    )


def _exposure(ax: Axes, fit: PriceSurvivalResult) -> None:
    curve = fit.curve
    prices = curve["price"].to_numpy()
    width = 0.62 * np.min(np.diff(prices))
    bars = ax.bar(prices, curve["exposure"], width=width, color=_ACCENT)
    for bar, valid in zip(bars, curve["is_valid"], strict=True):
        if not valid:
            bar.set(facecolor="white", edgecolor=_MUTED, hatch="////")
    if not curve["is_valid"].all():
        _note(ax, "Hatched bars excluded")


def panel(
    fit: PriceSurvivalResult,
    metric: Metric,
    ax: Axes | None = None,
    *,
    reference: float | None = None,
    band: Band | None = None,
) -> Axes:
    """Draw a single response view without changing other axes."""
    ax = _axes(ax)
    if metric == "exposure":
        _exposure(ax, fit)
    else:
        _line(ax, fit, metric, compare=False, reference=reference, band=band)
        if metric == "survival":
            _survival_points(ax, fit)
    _style(ax, metric, fit.curve["price"].to_numpy())
    return ax


def _heading(fig: Figure, title: str, details: str) -> None:
    fig.suptitle(
        title,
        x=0.052,
        y=0.94,
        va="center",
        ha="left",
        fontsize=21,
        fontweight="bold",
        color=_INK,
    )
    fig.text(0.965, 0.94, details, ha="right", va="center", fontsize=11, color=_MUTED)


def overview(
    fit: PriceSurvivalResult,
    level: float | None,
    n: int,
    seed: int | None,
    reference: float | None,
) -> Figure:
    """Show the fit and the exposure supporting it."""
    reference = positive(reference, "reference_price")
    if reference is not None:
        low, high = fit.price_range
        if not low <= reference <= high:
            raise ValueError("reference_price must be inside the fitted price range.")
        if isinstance(fit.distribution, Uniform) and reference >= required(
            fit.distribution.upper
        ):
            raise ValueError("reference_price must be below the Uniform cutoff.")
    intervals = bands(fit, level, n, seed, reference)
    fig = _pyplot().figure(figsize=(12.5, 8.5), layout="none")
    grid = fig.add_gridspec(2, 2, height_ratios=(1, 1 if reference is not None else 0.65))
    fig.subplots_adjust(
        left=0.076, right=0.968, bottom=0.08, top=0.825, hspace=0.46, wspace=0.23
    )
    count = fit.diagnostics.n_valid_bins
    used = f"{count} of {len(fit.curve)} bins used"
    if fit.diagnostics.deviance is not None:
        details = f"{used}    ·    Poisson deviance {fit.diagnostics.deviance:.3f}"
    else:
        details = f"{used}    ·    Log-scale R² {required(fit.diagnostics.fit_r2):.3f}"
    _heading(fig, f"{type(fit.distribution).__name__} price response", details)
    panel(fit, "survival", fig.add_subplot(grid[0, 0]))
    panel(fit, "elasticity", fig.add_subplot(grid[0, 1]), band=intervals.get("elasticity"))
    if reference is not None:
        panel(
            fit,
            "revenue",
            fig.add_subplot(grid[1, 0]),
            reference=reference,
            band=intervals.get("revenue"),
        )
    exposure = panel(
        fit, "exposure", fig.add_subplot(grid[1, :] if reference is None else grid[1, 1])
    )
    for ax in fig.axes:
        ax.set_xlim(exposure.get_xlim())
    return fig


def _compare(
    ax: Axes, comparison: DistributionComparison, metric: ComparisonMetric
) -> list[Line2D]:
    lines = [_line(ax, result, metric, compare=True) for result in comparison.results.values()]
    fit = next(iter(comparison.results.values()))
    _style(ax, metric, fit.curve.loc[fit.curve["is_valid"], "price"].to_numpy())
    return lines


def comparison_panel(
    comparison: DistributionComparison, metric: ComparisonMetric, ax: Axes | None = None
) -> Axes:
    """Use a stable color and line pattern for each fitted distribution."""
    # Caller-owned figures may have no room outside their axes.
    standalone = ax is None
    ax = _axes(ax)
    lines = _compare(ax, comparison, metric)
    ax.legend(
        handles=lines,
        ncols=min(3, len(lines)) if standalone else 1,
        loc="upper center" if standalone else "best",
        bbox_to_anchor=(0.5, -0.19) if standalone else None,
        frameon=not standalone,
        edgecolor="none",
        handlelength=3.0,
        fontsize=9.5,
        labelcolor=_INK,
    )
    return ax


def comparison_overview(comparison: DistributionComparison) -> Figure:
    """Show survival and point elasticity with a shared legend."""
    fig, (left, right) = _pyplot().subplots(1, 2, figsize=(13.2, 5.7), layout="none")
    fig.subplots_adjust(left=0.06, right=0.97, bottom=0.12, top=0.70, wspace=0.19)
    count = len(comparison.results)
    details = f"{count} of {count + len(comparison.errors)} models fitted"
    if comparison.errors:
        details += f"    ·    {len(comparison.errors)} failed"
    _heading(fig, "Price response by distribution", details)
    lines = _compare(left, comparison, "survival")
    _compare(right, comparison, "elasticity")
    fig.legend(
        handles=lines,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.875),
        frameon=False,
        handlelength=3.2,
        ncols=len(lines),
        fontsize=10.5,
        labelcolor=_INK,
    )
    return fig
