from contextlib import nullcontext

import numpy as np
import pandas as pd
import pytest

from survprice import LimitedPriceDataWarning, PriceSurvival, ZeroSalesWarning
from survprice.distributions import Exponential, Logistic, Pareto, Uniform, Weibull


def test_default_preserves_prices_before_and_after_aggregation() -> None:
    prices = np.arange(100, 190, 10)
    daily = pd.DataFrame({"p": np.repeat(prices, [10, 2, 2, 2, 2, 2, 2, 2, 2])})
    daily["q"] = 200 - daily["p"]
    totals = daily.groupby("p", as_index=False).agg(q=("q", "sum"), days=("q", "size"))

    raw = PriceSurvival().fit(daily, price="p", quantity="q")
    grouped = PriceSurvival().fit(totals, price="p", quantity="q", exposure="days")

    np.testing.assert_array_equal(raw.curve.price, prices)
    pd.testing.assert_frame_equal(raw.curve, grouped.curve)
    assert raw.elasticity(140) == pytest.approx(grouped.elasticity(140))


def test_auto_keeps_distinct_prices_at_the_bin_limit() -> None:
    prices = np.array([1, 1, 1, 1, 1, 2, 3])
    data = pd.DataFrame({"p": prices, "q": 10 - prices, "days": 2})
    auto = PriceSurvival(binning="auto", n_bins=3).fit(
        data, price="p", quantity="q", exposure="days"
    )
    np.testing.assert_array_equal(auto.curve.price, [1, 2, 3])


@pytest.mark.parametrize(
    ("binning", "means", "counts"),
    [
        ("auto", [2, 7], [3, 3]),
        ("quantile", [2, 7], [3, 3]),
        ("uniform", [2.5, 8.5], [4, 2]),
        ("exact", [1, 2, 3, 4, 8, 9], [1] * 6),
    ],
)
def test_bin_boundaries(binning, means, counts) -> None:
    data = pd.DataFrame({"p": [9, 2, 8, 4, 1, 3], "q": [1, 8, 2, 6, 9, 7]}, index=[3] * 6)
    with pytest.warns(LimitedPriceDataWarning) if len(means) == 2 else nullcontext():
        result = PriceSurvival(binning=binning, n_bins=2, min_exposure=1).fit(
            data, price="p", quantity="q"
        )
    np.testing.assert_array_equal(result.curve.price, means)
    np.testing.assert_array_equal(result.curve.exposure, counts)
    assert result.curve.quantity.sum() == 33


def test_uniform_excluded_high_price_beyond_cutoff() -> None:
    data = pd.DataFrame({"p": [0, 0, 2, 2, 8], "q": [4, 4, 2, 2, 0]})
    result = PriceSurvival(distribution=Uniform(4), min_exposure=2).fit(
        data, price="p", quantity="q"
    )
    np.testing.assert_allclose(result.curve.fitted_survival, [1, 0.5, 0])
    np.testing.assert_allclose(result.curve.elasticity, [0, -1, np.nan])
    assert result.diagnostics.price_span is None


def test_quantile_ties_keep_all_sales() -> None:
    data = pd.DataFrame({"p": [1] * 6 + [2] * 2 + [3] * 2, "q": [5] * 6 + [3] * 2 + [1] * 2})
    with pytest.warns(LimitedPriceDataWarning):
        result = PriceSurvival(binning="quantile", n_bins=3).fit(data, price="p", quantity="q")
    assert result.curve.exposure.sum() == 10
    assert result.curve.quantity.sum() == 38
    assert result.diagnostics.n_valid_bins == 2


@pytest.mark.parametrize(
    ("settings", "error"),
    [
        ({"distribution": "weibull"}, "distribution"),
        ({"binning": "missing"}, "binning"),
        ({"n_bins": 1}, "n_bins"),
        ({"monotonic": 1}, "monotonic"),
        ({"method": "invalid"}, "method"),
        ({"min_exposure": -1}, "min_exposure"),
    ],
)
def test_configuration_errors(settings, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        PriceSurvival(**settings)


@pytest.mark.parametrize(
    ("p", "q", "error"),
    [
        ([], [], "observation"),
        ([1, 1], [1, 2], "two price bins"),
        ([1, 2], [0, 0], "positive sales"),
        ([1, 2], [2, 2], "Flat demand"),
        ([1, 2], [1, 2], "Flat demand"),
        ([1, 2], [1, -2], "nonnegative"),
        ([1, np.inf], [1, 2], "finite"),
        ([1, 2], [1, np.nan], "finite"),
        (["1", "2"], [2, 1], "real numbers"),
        ([1, 2], [True, False], "real numbers"),
    ],
)
def test_invalid_observations(p, q, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        PriceSurvival(min_exposure=1).fit(
            pd.DataFrame({"p": p, "q": q}), price="p", quantity="q"
        )


def test_invalid_columns_and_exposure() -> None:
    data = pd.DataFrame({"p": [1, 2], "q": [10, 5], "days": [0, 1], "t": [1, None]})
    estimator = PriceSurvival()
    with pytest.raises(ValueError, match="either time or exposure"):
        estimator.fit(data, price="p", quantity="q", time="t", exposure="days")
    with pytest.raises(ValueError, match="distinct columns"):
        estimator.fit(data, price="p", quantity="p")
    with pytest.raises(ValueError, match="units"):
        estimator.fit(data, price="p", quantity="units")
    with pytest.raises(ValueError, match="missing periods"):
        estimator.fit(data, price="p", quantity="q", time="t")
    with pytest.raises(ValueError, match="positive"):
        estimator.fit(data, price="p", quantity="q", exposure="days")


def test_aggregation_overflow() -> None:
    data = pd.DataFrame({"p": [1, 1, 2, 2], "q": [1e308, 1e308, 5, 4]})
    with pytest.raises(FloatingPointError, match="Nonfinite"):
        PriceSurvival().fit(data, price="p", quantity="q")


@pytest.mark.parametrize(
    ("family", "error"),
    [
        (Pareto(minimum=20), "Pareto tail"),
        (Uniform(upper=10), "upper"),
        (Weibull(), "three|3 eligible"),
        (Logistic(location=1e9), "identifiable"),
    ],
)
def test_unidentifiable_parameters(family, error: str) -> None:
    data = pd.DataFrame({"p": [5, 5, 10, 10], "q": [10, 10, 5, 5]})
    with pytest.raises(ValueError, match=error):
        PriceSurvival(distribution=family).fit(data, price="p", quantity="q")


def test_no_implicit_parameter_values() -> None:
    with pytest.raises(ValueError, match=r"PriceSurvival\.fit"):
        Exponential().survival(20)
    with pytest.raises(ValueError, match=r"PriceSurvival\.fit"):
        Weibull(shape=1.5).hazard(20)


def test_increasing_unconstrained_fit() -> None:
    data = pd.DataFrame({"p": [5, 5, 10, 10], "q": [1, 1, 5, 5]})
    with pytest.raises(ValueError, match="decreasing"):
        PriceSurvival(monotonic=False).fit(data, price="p", quantity="q")


@pytest.mark.parametrize("method", ["log_ls", "poisson"])
def test_optional_filter_includes_singletons_and_fractional_exposure(method):
    data = pd.DataFrame({"p": [10, 20, 30], "q": [12, 9, 3], "t": [0.5, 1, 2]})
    options = dict(price="p", quantity="q")
    estimator = PriceSurvival(method=method)
    assert estimator.min_exposure is None
    assert estimator.fit(data, **options).curve.is_valid.all()
    assert estimator.fit(data, exposure="t", **options).curve.is_valid.all()
    with pytest.warns(LimitedPriceDataWarning):
        filtered = PriceSurvival(method=method, min_exposure=1).fit(
            data, exposure="t", **options
        )
    assert filtered.price_range == (20, 30)
    assert filtered.curve.is_valid.tolist() == [False, True, True]


@pytest.mark.parametrize("method", ["log_ls", "poisson"])
def test_excluded_peak_does_not_change_fit_or_resampling(method):
    daily = pd.DataFrame(
        {"p": np.repeat([300, 400, 500, 600, 700], 5), "q": np.repeat([20, 12, 14, 4, 0], 5)}
    )
    extra = pd.DataFrame({"p": [250], "q": [100]})
    model = PriceSurvival(method=method, min_exposure=2)
    with pytest.warns(ZeroSalesWarning) if method == "log_ls" else nullcontext():
        a = model.fit(daily, price="p", quantity="q")
        b = model.fit(pd.concat([daily, extra]), price="p", quantity="q")
    assert b.curve.empirical_survival.iloc[0] == 5
    assert a.params == b.params
    assert a.elasticity(500) == b.elasticity(500)
    assert a._bootstrap is not None
    assert b._bootstrap is not None
    assert a._bootstrap.draws(8, 1) == b._bootstrap.draws(8, 1)
    with pytest.raises(ValueError, match="positive sales"):
        model.fit(pd.concat([daily.assign(q=0), extra]), price="p", quantity="q")
