import sys
from io import BytesIO

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle

from survprice import (
    LimitedPriceDataWarning,
    PriceSurvival,
    PriceSurvivalResult,
    compare_distributions,
)
from survprice.distributions import Exponential, Pareto, Weibull


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture
def sales() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "p": [5, 10, 20, 30, 40, 50],
            "q": [94, 160, 100, 240, 40, 5],
            "w": [1, 2, 4, 6, 2, 1],
        }
    )


@pytest.fixture
def fitted(sales: pd.DataFrame) -> PriceSurvivalResult:
    return PriceSurvival(min_exposure=2).fit(sales, price="p", quantity="q", exposure="w")


def test_overview_and_vector_export(fitted: PriceSurvivalResult) -> None:
    original = fitted.curve.copy()
    style = mpl.rcParams["axes.prop_cycle"]
    fig = fitted.plot()
    assert len(fig.axes) == 3
    survival, elasticity, exposure = fig.axes
    assert exposure.get_position().width > 2 * elasticity.get_position().width
    assert survival.get_title(loc="left") == "Relative demand"
    assert all(ax.get_xlabel() == "Price" for ax in fig.axes)
    for ax in (survival, elasticity):
        line = next(line for line in ax.lines if line.get_label() == "Exponential")
        prices = np.asarray(line.get_xdata())
        assert (min(prices), max(prices)) == fitted.price_range
        if ax is elasticity:
            np.testing.assert_allclose(np.asarray(line.get_ydata()), fitted.elasticity(prices))
        else:
            p = fitted.curve.query("is_valid").price.to_numpy()
            slope, offset = np.polyfit(
                p, np.log(np.array([80, 34, 34, 20]) / 80), 1, w=np.sqrt([2, 4, 6, 2])
            )
            np.testing.assert_allclose(
                np.asarray(line.get_ydata()), np.exp(offset + slope * prices)
            )
            assert fitted.curve.fitted_relative_demand.isna().equals(~fitted.curve.is_valid)
    assert any(np.all(np.asarray(line.get_ydata()) == -1) for line in elasticity.lines)
    bars = [bar for bar in exposure.patches if isinstance(bar, Rectangle)]
    np.testing.assert_array_equal([bar.get_height() for bar in bars], [1, 2, 4, 6, 2, 1])
    assert all(ax.get_xlim() == exposure.get_xlim() for ax in fig.axes)
    assert [bool(bar.get_hatch()) for bar in bars] == [
        True,
        False,
        False,
        False,
        False,
        True,
    ]
    svg = BytesIO()
    fig.savefig(svg, format="svg")
    assert b"<svg" in svg.getvalue()
    pd.testing.assert_frame_equal(fitted.curve, original)
    assert mpl.rcParams["axes.prop_cycle"] == style


def test_survival_points_and_steps(fitted: PriceSurvivalResult) -> None:
    ax = fitted.plot_survival()
    points = next(c for c in ax.collections if c.get_label() == "Observed")
    excluded = next(c for c in ax.collections if c.get_label() == "Excluded")
    np.testing.assert_allclose(
        np.asarray(points.get_offsets())[:, 1], np.array([80, 25, 40, 20]) / 80
    )
    np.testing.assert_array_equal(np.asarray(excluded.get_offsets())[:, 0], [5, 50])
    step = next(line for line in ax.lines if line.get_label() == "Isotonic")
    np.testing.assert_array_equal(step.get_xdata(), [10, 20, 30, 40])
    np.testing.assert_allclose(np.asarray(step.get_ydata()), np.array([80, 34, 34, 20]) / 80)
    assert step.get_drawstyle() == "steps-mid"


def test_supplied_axes_and_no_isotonic(sales: pd.DataFrame) -> None:
    fit = PriceSurvival(monotonic=False, min_exposure=1).fit(
        sales, price="p", quantity="q", exposure="w"
    )
    fig, grid = plt.subplots(2, 2, layout="constrained", figsize=(10, 8))
    methods = (fit.plot_survival, fit.plot_elasticity, fit.plot_hazard, fit.plot_exposure)
    for plot, ax in zip(methods, grid.flat, strict=True):
        previous = ax.axvline(20)
        assert plot(ax=ax) is ax
        assert previous in ax.lines
    assert "Isotonic" not in grid[0, 0].get_legend_handles_labels()[1]
    assert "Excluded" not in grid[0, 0].get_legend_handles_labels()[1]
    assert plt.get_fignums() == [fig.number]
    fig.canvas.draw()


def test_zero_hazard_boundary() -> None:
    data = pd.DataFrame({"p": [0, 10, 20], "q": [10, 5, 3]})
    fit = PriceSurvival(distribution=Weibull(0.5, 10), min_exposure=1).fit(
        data, price="p", quantity="q"
    )
    ax = fit.plot_hazard()
    assert any("∞" in label.get_text() for label in ax.texts)
    line = ax.lines[0]
    assert np.isfinite(line.get_ydata()).all()
    assert min(np.asarray(line.get_xdata())) > 0
    assert ax.get_xlim()[0] <= 0
    assert ax.get_xlim()[1] >= 20
    ax.figure.canvas.draw()


def test_pareto_threshold_and_supplied_axes(sales: pd.DataFrame) -> None:
    fit = PriceSurvival(distribution=Pareto(shape=2, minimum=23.456)).fit(
        sales, price="p", quantity="q", exposure="w"
    )
    ax = fit.plot_elasticity()
    line = next(line for line in ax.lines if line.get_label() == "Pareto")
    p, e = np.asarray(line.get_data())
    index = np.searchsorted(p, 23.456)
    assert p[index] == 23.456
    assert p[index - 1] == np.nextafter(23.456, 0)
    assert e[index - 1] == 0
    assert e[index] == -2


def test_comparison_uses_consistent_model_styles() -> None:
    data = pd.DataFrame(
        {"p": [40, 60, 80, 100, 120, 140, 160], "q": [95, 88, 73, 50, 27, 12, 5]}
    )
    compare = compare_distributions(data, price="p", quantity="q", min_exposure=1)
    fig = compare.plot()
    survival, elasticity = fig.axes
    assert len(fig.legends[0].get_texts()) == 6
    for result in compare.results.values():
        label = type(result.distribution).__name__
        left = next(line for line in survival.lines if line.get_label() == label)
        right = next(line for line in elasticity.lines if line.get_label() == label)
        assert left.get_color() == right.get_color()
        assert left.get_linestyle() == right.get_linestyle()
        np.testing.assert_allclose(
            np.interp(result.curve.price.to_numpy(), *np.asarray(left.get_data())),
            result.curve.fitted_relative_demand,
            rtol=2e-4,
        )
        np.testing.assert_allclose(
            np.asarray(right.get_ydata()), result.elasticity(right.get_xdata())
        )
    fig.canvas.draw()
    assert isinstance(compare.plot_survival(), Axes)
    custom, ax = plt.subplots()
    ax.set_xticks([50, 100, 150])
    assert compare.plot_elasticity(ax=ax) is ax
    np.testing.assert_array_equal(ax.get_xticks(), [50, 100, 150])
    legend = ax.get_legend()
    assert legend is not None
    assert len(legend.get_texts()) == 6
    custom.canvas.draw()
    assert custom.bbox.fully_contains(*legend.get_window_extent().get_points()[0])
    assert custom.bbox.fully_contains(*legend.get_window_extent().get_points()[1])


def test_comparison_reports_failed_fits() -> None:
    with pytest.warns(LimitedPriceDataWarning):
        comparison = compare_distributions(
            pd.DataFrame({"p": [10, 20], "q": [30, 15]}),
            price="p",
            quantity="q",
            distributions=[Weibull(), Exponential()],
            min_exposure=1,
        )
    fig = comparison.plot()
    assert [t.get_text() for t in fig.legends[0].get_texts()] == ["Exponential"]
    assert any("1 failed" in t.get_text() for t in fig.texts)


def test_missing_extra_is_actionable(fitted: PriceSurvivalResult, monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    with pytest.raises(ImportError, match=r"survprice\[plot\]"):
        fitted.plot()


@pytest.mark.parametrize("method", ["log_ls", "poisson"])
def test_perfect_fit_with_lower_price_excluded(method):
    data = pd.DataFrame(
        {"p": [90, 100, 110, 120], "q": [10, 100, 50, 25], "days": [1, 5, 5, 5]}
    )
    fit = PriceSurvival(min_exposure=2, method=method).fit(
        data, price="p", quantity="q", exposure="days"
    )
    np.testing.assert_allclose(fit.curve.fitted_survival, [1, 0.5, 0.25, 0.125])
    np.testing.assert_allclose(fit.curve.fitted_relative_demand, [np.nan, 1, 0.5, 0.25])
    ax = fit.plot_survival()
    line = ax.lines[0]
    observed = np.asarray(ax.collections[0].get_offsets())
    np.testing.assert_allclose(
        np.interp(observed[:, 0], *np.asarray(line.get_data())), observed[:, 1]
    )


def test_poisson_line_preserves_total_counts(sales):
    fit = PriceSurvival(method="poisson").fit(sales, price="p", quantity="q", exposure="w")
    expected = fit.curve.fitted_relative_demand * fit.curve.demand.max() * sales.w
    assert expected.sum() == pytest.approx(sales.q.sum())
