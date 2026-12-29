"""Fixed-price percentile intervals checked against resampled public fits."""

import json
import sys
from dataclasses import asdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from survprice import (
    ConfidenceInterval,
    ExtrapolationWarning,
    LimitedPriceDataWarning,
    PriceSurvival,
    ZeroSalesWarning,
    compare_distributions,
)
from survprice._bootstrap import interval, revenue_change
from survprice.distributions import Exponential, Logistic, LogLogistic, Pareto, Uniform, Weibull


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture
def daily():
    return pd.DataFrame(
        {"p": np.repeat([10, 20, 30], 4), "q": [47, 42, 49, 45, 28, 26, 22, 27, 8, 15, 11, 12]}
    )


@pytest.mark.parametrize(
    ("family", "truth"),
    [
        (Exponential(), Exponential(0.004)),
        (Pareto(), Pareto(2, 300)),
        (Uniform(), Uniform(800)),
        (Weibull(), Weibull(2, 500)),
        (Logistic(), Logistic(500, 125)),
        (LogLogistic(), LogLogistic(4, 500)),
    ],
)
@pytest.mark.parametrize("method", ["poisson", "log_ls"])
def test_all_families_fit_free_parameters(family, truth, method):
    p = np.arange(300, 701, 100, dtype=float)
    mean = 1000 * np.asarray(truth.demand_ratio(500, p))
    y = np.round(mean[:, None] + [-7, 0, 7])
    table = pd.DataFrame({"p": np.repeat(p, 3), "q": y.ravel()})
    result = PriceSurvival(distribution=family, method=method).fit(
        table, price="p", quantity="q"
    )
    sample = result._bootstrap
    assert sample is not None
    draws = sample.draws(8, 13)
    assert all(isinstance(model, type(truth)) for model in draws)
    elasticities = np.array([model.elasticity(500) for model in draws])
    ci = result.elasticity_interval(500, n_bootstrap=8, random_state=13)
    np.testing.assert_allclose([ci.lower, ci.upper], np.percentile(elasticities, [2.5, 97.5]))
    expected = 100 * (p / 500 * result.demand_ratio(500, p) - 1)
    np.testing.assert_allclose(result.revenue_change(500, p), expected, atol=1e-12)
    assert np.ptp(elasticities) > 0
    np.testing.assert_allclose(elasticities, truth.elasticity(500), rtol=0.05)
    np.testing.assert_allclose(
        revenue_change(truth, p, 500),
        100 * (p / 500 * truth.demand_ratio(500, p) - 1),
        atol=1e-12,
    )


@pytest.mark.parametrize(
    ("method", "monotonic"), [("poisson", False), ("log_ls", True), ("log_ls", False)]
)
def test_resampled_pairs_match_fresh_fits(method, monotonic):
    # First price excluded, different exposures, partially rising middle, last day zero.
    table = pd.DataFrame(
        {
            "p": [5, 10, 10, 20, 20, 20, 30, 30, 40, 40, 40],
            "q": [5000, 70, 180, 34, 28, 16, 55, 42, 8, 0, 9],
            "t": [1, 1, 3, 2, 1, 1, 1, 2, 2, 1, 1],
        }
    )
    estimator = PriceSurvival(method=method, monotonic=monotonic, min_exposure=2)
    result = estimator.fit(table, price="p", quantity="q", exposure="t")
    sample = result._bootstrap
    assert sample is not None
    rng = np.random.default_rng(42)
    expected = []
    for _ in range(25):
        rows = [table.iloc[[0]]]
        for _, group in table.iloc[1:].groupby("p"):
            rows.append(group.iloc[rng.choice(len(group), len(group), replace=True)])
        ref = estimator.fit(pd.concat(rows), price="p", quantity="q", exposure="t")
        expected.append([ref.elasticity(20), 100 * (1.15 * ref.demand_ratio(20, 23) - 1)])
    draws = sample.draws(25, 42)
    assert len(draws) == 25
    e = result.elasticity_interval(20, confidence_level=0.9, n_bootstrap=25, random_state=42)
    revenue = interval(draws, np.array(23.0), 0.9, 25, 20)
    np.testing.assert_allclose(
        [[e.lower, revenue.lower], [e.upper, revenue.upper]],
        np.percentile(np.asarray(expected), [5, 95], axis=0),
        atol=1e-12,
    )


def test_periods_combined_before_sampling_and_input_is_detached(daily):
    rows = daily.assign(day=np.tile(np.arange(4), 3))
    split = pd.concat([rows.assign(q=rows.q - 1), rows.assign(q=1)])
    split = split.sort_values("p", ascending=False, kind="stable")
    estimator = PriceSurvival(method="poisson")
    fit = estimator.fit(split, price="p", quantity="q", time="day")
    raw = estimator.fit(daily, price="p", quantity="q")
    split.loc[:, "q"] = 999
    daily.loc[:, "q"] = 999
    assert fit._bootstrap is not None
    assert raw._bootstrap is not None
    assert fit._bootstrap.draws(30, 8) == raw._bootstrap.draws(30, 8)
    assert "_bootstrap" not in repr(fit)
    assert "_bootstrap" not in fit.summary()


def test_single_fit_lazy_cache_and_both_panels(daily, monkeypatch):
    fit = PriceSurvival().fit(daily, price="p", quantity="q")
    assert fit._bootstrap is not None
    original = fit._bootstrap._refit
    calls = []

    def record(rng):
        calls.append(True)
        return original(rng)

    monkeypatch.setattr(fit._bootstrap, "_refit", record)
    fig = fit.plot(reference_price=17.321)
    assert not calls
    assert not fig.axes[2].collections
    fig = fit.plot(
        reference_price=17.321, confidence_level=0.95, n_bootstrap=40, random_state=31
    )
    fig.canvas.draw()
    assert len(calls) == 40
    assert [len(ax.collections) for ax in fig.axes] == [1, 1, 1, 0]
    elasticity, revenue = fig.axes[1:3]
    assert "95% pointwise CI" in str(elasticity.collections[0].get_label())
    line = next(line for line in revenue.lines if line.get_label() == "Exponential")
    x, y = np.asarray(line.get_data())
    np.testing.assert_allclose(
        y, 100 * (x / 17.321 * fit.demand_ratio(17.321, x) - 1), atol=1e-12
    )
    vertices = np.asarray(revenue.collections[0].get_paths()[0].vertices)
    at_reference = vertices[vertices[:, 0] == 17.321, 1]
    float_ci = fit.elasticity_interval(20, n_bootstrap=40, random_state=31)
    envelope = np.asarray(elasticity.collections[0].get_paths()[0].vertices)
    at_twenty = envelope[envelope[:, 0] == 20, 1]
    np.testing.assert_allclose(np.sort(at_twenty), [float_ci.lower, float_ci.upper])
    assert len(at_reference) == 2
    assert np.all(at_reference == 0)
    ax = fit.plot_elasticity(confidence_level=0.95, n_bootstrap=40, random_state=31)
    np.testing.assert_array_equal(
        ax.collections[0].get_paths()[0].vertices,
        elasticity.collections[0].get_paths()[0].vertices,
    )
    fit.plot(confidence_level=0.8, n_bootstrap=40, random_state=31)
    assert len(calls) == 40
    fit.plot_elasticity(n_bootstrap=40, confidence_level=0.9, random_state=32)
    fit.plot_elasticity(n_bootstrap=10, confidence_level=0.9, random_state=32)
    assert len(calls) == 90


def test_comparison_retains_fixed_parameters_and_separate_caches(daily):
    comparison = compare_distributions(
        daily, price="p", quantity="q", distributions=[Exponential(), Weibull(shape=1)]
    )
    a = comparison.results["exponential"]._bootstrap
    b = comparison.results["weibull"]._bootstrap
    assert a is not None
    assert b is not None
    assert a.units is b.units
    draws = b.draws(10, 8)
    assert all(isinstance(w, Weibull) and w.shape == 1 for w in draws)
    np.testing.assert_allclose(
        [w.elasticity(20) for w in draws], [e.elasticity(20) for e in a.draws(10, 8)], rtol=1e-5
    )


def test_uniform_support_is_pointwise_and_requires_valid_baseline():
    draws = (Uniform(30),) * 8 + (Uniform(20),) * 2
    p = np.array([0.0, 10.0, 20.0, 30.0])
    band = interval(draws, p, 0.95, 10)
    np.testing.assert_allclose(band.lower, [0, -1, np.nan, np.nan])
    np.testing.assert_allclose(band.upper, [0, -0.5, np.nan, np.nan])
    revenue = interval(draws, p, 0.95, 10, 10)
    np.testing.assert_allclose(revenue.lower, [-100, 0, -100, -100])
    np.testing.assert_allclose(revenue.upper, [-100, 0, 0, -100], atol=1e-12)
    with pytest.raises(ValueError, match="90%"):
        interval(draws, p, 0.95, 10, 20)
    table = pd.DataFrame({"p": [10, 20, 30], "q": [10, 4, 0], "d": [5] * 3})
    fit = PriceSurvival(distribution=Uniform(25), method="poisson").fit(
        table, price="p", quantity="q", exposure="d"
    )
    with pytest.raises(ValueError, match="cutoff"):
        fit.plot(reference_price=25)
    assert not plt.get_fignums()


@pytest.mark.parametrize(
    "setting",
    [{"confidence_level": v} for v in [0, 1, 1.1, True, np.nan]]
    + [{"n_bootstrap": v} for v in [1, False, 2.1]]
    + [{"random_state": v} for v in [-1, True, 0.5]]
    + [{"reference_price": v} for v in [0, -5, 8, 40, np.inf]],
)
def test_invalid_options_fail_before_plotting(daily, setting):
    fit = PriceSurvival().fit(daily, price="p", quantity="q")
    with pytest.raises(ValueError, match=next(iter(setting))):
        fit.plot(**({"confidence_level": 0.95} | setting))
    assert not plt.get_fignums()


def test_repeated_prices_required(daily):
    totals = daily.groupby("p", as_index=False).q.sum().assign(t=4)
    one = PriceSurvival().fit(totals, price="p", quantity="q", exposure="t")
    with pytest.warns(LimitedPriceDataWarning):
        pooled = PriceSurvival(binning="uniform", n_bins=2).fit(daily, price="p", quantity="q")
    same_day = PriceSurvival(min_exposure=1).fit(
        daily.assign(day=1), price="p", quantity="q", time="day"
    )
    single = daily.iloc[[0, 4, 5, 6, 7, 8, 9, 10, 11]]
    few = PriceSurvival(min_exposure=1).fit(single, price="p", quantity="q")
    for result in (one, pooled, same_day, few):
        with pytest.raises(ValueError, match="independent rows"):
            result.plot(confidence_level=0.95)
    assert not plt.get_fignums()


def test_failed_draws_do_not_produce_a_misleading_band():
    tab = pd.DataFrame({"p": [1, 1, 2, 2], "q": [1, 0, 0, 0]})
    with pytest.warns((ZeroSalesWarning, LimitedPriceDataWarning)):
        fit = PriceSurvival().fit(tab, price="p", quantity="q")
    with pytest.raises(ValueError, match="of 100 bootstrap fits"):
        fit.plot(confidence_level=0.95, n_bootstrap=100, random_state=11)
    assert not plt.get_fignums()


def test_poisson_skips_resamples_without_sales():
    rows = pd.DataFrame({"p": [1, 1, 2, 2], "q": [1, 0, 0, 0]})
    fit = PriceSurvival(distribution=Exponential(1), method="poisson").fit(
        rows, price="p", quantity="q"
    )
    assert fit._bootstrap is not None
    with pytest.raises(ValueError, match="of 100 bootstrap fits"):
        fit._bootstrap.draws(100, 11)


def test_numerical_methods_without_matplotlib(daily, monkeypatch):
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    fit = PriceSurvival().fit(daily, price="p", quantity="q")
    ci = fit.elasticity_interval(20, random_state=42, n_bootstrap=100)
    assert isinstance(ci, ConfidenceInterval)
    report = json.loads(json.dumps(asdict(ci), allow_nan=False))
    assert report["confidence_level"] == 0.95
    assert report["random_state"] == 42
    assert report["successful"] == report["attempts"] == 100
    assert isinstance(ci.lower, float)
    assert isinstance(ci.upper, float)
    assert ci.lower < fit.elasticity(20) < ci.upper
    grid = np.array([[10, 15], [20, 25]])
    vector = fit.elasticity_interval(grid, random_state=42, n_bootstrap=100)
    np.testing.assert_allclose(vector.lower, grid * ci.lower / 20)
    np.testing.assert_allclose(vector.upper, grid * ci.upper / 20)
    assert fit.revenue_change(20, 20) == 0.0
    assert isinstance(fit.revenue_change(20, 21), float)
    np.testing.assert_allclose(
        fit.revenue_change(20, grid), 100 * (grid / 20 * fit.demand_ratio(20, grid) - 1)
    )
    assert not plt.get_fignums()


def test_interval_and_revenue_domains(daily):
    fit = PriceSurvival().fit(daily, price="p", quantity="q")
    with pytest.raises(ValueError, match="one price"):
        fit.elasticity_interval([])
    with pytest.raises(ValueError, match="confidence_level"):
        fit.elasticity_interval(20, confidence_level=1)
    for price in (-1, 0, 9, 33, np.nan):
        with pytest.raises(ValueError, match="from_price"):
            fit.revenue_change(price, 20)
    with pytest.raises(ValueError, match="to_price"):
        fit.revenue_change(20, -1)
    with pytest.warns(ExtrapolationWarning):
        assert fit.revenue_change(20, 0) == -100
    with pytest.warns(ExtrapolationWarning):
        fit.elasticity_interval(40, n_bootstrap=20, random_state=7)
    aggregate = PriceSurvival().fit(
        daily.groupby("p", as_index=False).q.sum(), price="p", quantity="q"
    )
    with pytest.raises(ValueError, match="independent"):
        aggregate.elasticity_interval(20)


def test_fixed_curve_interval_and_zero_revenue():
    table = pd.DataFrame({"p": [10, 10, 20, 20, 30, 30], "q": [10, 8, 4, 5, 0, 0]})
    fit = PriceSurvival(distribution=Uniform(25), method="poisson").fit(
        table, price="p", quantity="q"
    )
    ci = fit.elasticity_interval(20, n_bootstrap=12, random_state=7)
    assert ci.lower == ci.upper == fit.elasticity(20)
    assert fit.revenue_change(20, 30) == -100
    with pytest.raises(ValueError, match="upper"):
        fit.elasticity_interval(25)
    with pytest.raises(ValueError, match="cutoff"):
        fit.revenue_change(25, 20)
