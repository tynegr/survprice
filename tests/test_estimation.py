import json
import math
from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from survprice import (
    ExtrapolationWarning,
    LimitedPriceDataWarning,
    PriceSurvival,
    ZeroSalesWarning,
)
from survprice.distributions import Exponential, Logistic, LogLogistic, Pareto, Uniform, Weibull

Model = Exponential | Logistic | LogLogistic | Pareto | Uniform | Weibull


@pytest.mark.parametrize(
    ("family", "truth"),
    [
        (Exponential(), Exponential(0.012)),
        (Uniform(), Uniform(240)),
        (Pareto(), Pareto(1.7, 40)),
        (Pareto(minimum=80), Pareto(2, 80)),
        (Logistic(), Logistic(95, 18)),
        (Logistic(location=95), Logistic(95, 18)),
        (Logistic(scale=18), Logistic(95, 18)),
        (Weibull(), Weibull(1.7, 115)),
        (Weibull(shape=1.7), Weibull(1.7, 115)),
        (Weibull(scale=115), Weibull(1.7, 115)),
        (LogLogistic(), LogLogistic(2.4, 115)),
        (Exponential(0.012), Exponential(0.012)),
    ],
)
def test_recover_parameters_and_price_effects(family: Model, truth: Model) -> None:
    p = np.arange(40, 201, 10)
    days = np.arange(2, 2 + len(p))
    sales = pd.DataFrame({"p": p, "q": 173 * days * truth.survival(p), "t": days})
    result = PriceSurvival(distribution=family, binning="exact").fit(
        sales, price="p", quantity="q", exposure="t"
    )
    assert result.params == pytest.approx(asdict(truth), rel=1e-6)
    assert result.diagnostics.fit_r2 == pytest.approx(1)
    assert result.price_range == (40, 200)
    assert result.survival(40) == 1
    np.testing.assert_allclose(result.survival(p), truth.demand_ratio(40, p), rtol=1e-6)
    np.testing.assert_allclose(result.log_survival(p), np.log(result.survival(p)), atol=1e-12)
    np.testing.assert_allclose(result.hazard(p), truth.hazard(p), rtol=1e-6)
    np.testing.assert_allclose(result.elasticity(p), truth.elasticity(p), rtol=1e-6)
    np.testing.assert_allclose(result.demand_ratio(80, p), truth.demand_ratio(80, p), rtol=1e-6)
    json.dumps(result.summary(), allow_nan=False)


def test_weighted_pooling_and_free_intercept() -> None:
    data = pd.DataFrame({"p": [30, 20, 10, 40], "q": [240, 100, 240, 60], "t": [6, 4, 3, 3]})
    before = data.copy()
    result = PriceSurvival().fit(data, price="p", quantity="q", exposure="t")
    pd.testing.assert_frame_equal(data, before)
    curve = result.curve
    np.testing.assert_array_equal(curve.price, [10, 20, 30, 40])
    np.testing.assert_array_equal(curve.demand, [80, 25, 40, 20])
    np.testing.assert_allclose(curve.empirical_survival, [1, 25 / 80, 0.5, 0.25])
    np.testing.assert_allclose(curve.isotonic_survival, [1, 34 / 80, 34 / 80, 0.25])
    np.testing.assert_allclose(curve.fitted_survival, result.survival(curve.price))
    np.testing.assert_allclose(curve.elasticity, result.elasticity(curve.price))
    slope, intercept = np.polyfit(
        curve.price, np.log([80, 34, 34, 20]), 1, w=np.sqrt([3, 4, 6, 3])
    )
    assert result.params["rate"] == pytest.approx(-slope)
    assert intercept != pytest.approx(math.log(80))
    assert result.diagnostics.monotonicity == pytest.approx(1 - 15 / 90)
    assert result.diagnostics.sign_consistency == pytest.approx(2 / 3)
    raw = PriceSurvival(monotonic=False).fit(data, price="p", quantity="q", exposure="t")
    assert raw.curve.isotonic_survival.isna().all()
    assert raw.params["rate"] != pytest.approx(-slope)


def test_exposure_by_period_and_excluded_bins() -> None:
    data = pd.DataFrame(
        {
            "p": [5, 10, 10, 10, 20, 20],
            "week": [0, 1, 1, 2, 3, 4],
            "q": [100, 4, 6, 10, 5, 5],
        }
    )
    with pytest.warns(LimitedPriceDataWarning):
        result = PriceSurvival(min_exposure=2).fit(data, price="p", quantity="q", time="week")
    assert result.price_range == (10, 20)
    assert result.diagnostics.n_observations == 6
    assert result.diagnostics.n_unique_prices == 3
    assert result.diagnostics.n_valid_bins == 2
    np.testing.assert_array_equal(result.curve.exposure, [1, 2, 2])
    np.testing.assert_array_equal(result.curve.is_valid, [False, True, True])
    assert np.isnan(result.curve.isotonic_survival[0])
    assert result.curve.fitted_survival[0] == 1
    assert result.params["rate"] == pytest.approx(math.log(2) / 10)
    assert result.arc_elasticity(10, 20) == pytest.approx(-1)
    np.testing.assert_allclose(result.arc_elasticity([10, 20], [20, 10]), [-1, -1])
    with pytest.warns(ExtrapolationWarning, match="outside"):
        assert result.survival(5) == 1
    with pytest.raises(ValueError, match="distinct"):
        result.arc_elasticity(10, 10)


@settings(deadline=None)
@given(
    rate=st.floats(0.001, 0.03),
    units=st.floats(1, 1e6),
    currency=st.integers(1, 100),
)
def test_quantity_and_price_units(rate: float, units: float, currency: int) -> None:
    prices = np.repeat([10, 20, 40, 60], 2)
    data = pd.DataFrame({"p": prices * currency, "q": units * np.exp(-rate * prices)})
    result = PriceSurvival().fit(data, price="p", quantity="q")
    assert result.elasticity(40 * currency) == pytest.approx(-40 * rate)


def test_zero_sales_and_tail() -> None:
    data = pd.DataFrame({"p": [10000, 10001], "q": [10, 0]})
    with pytest.warns((ZeroSalesWarning, LimitedPriceDataWarning)):
        result = PriceSurvival(min_exposure=1).fit(data, price="p", quantity="q")
    np.testing.assert_array_equal(result.curve.empirical_survival, [1, 0])
    np.testing.assert_allclose(result.curve.isotonic_survival, [1, 1e-6])
    assert result.survival(10001) == pytest.approx(1e-6)
    assert result.params["rate"] == pytest.approx(math.log(1e6))
