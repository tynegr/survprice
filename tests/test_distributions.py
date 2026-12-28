import json
import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from survprice.distributions import (
    Exponential,
    Logistic,
    LogLogistic,
    Pareto,
    Uniform,
    Weibull,
)

Model = Exponential | Logistic | LogLogistic | Pareto | Uniform | Weibull


@pytest.mark.parametrize(
    ("model", "survival", "hazard", "elasticity"),
    [
        (Uniform(upper=4), 0.5, 0.5, -1),
        (Exponential(rate=0.5), 1 / math.e, 0.5, -1),
        (Pareto(shape=2, minimum=1), 0.25, 1, -2),
        (Logistic(location=2, scale=0.5), 0.5, 1, -2),
        (Weibull(shape=2, scale=1), math.exp(-4), 4, -8),
        (LogLogistic(shape=2, scale=1), 0.2, 0.8, -1.6),
    ],
)
def test_known_answers(model: Model, survival: float, hazard: float, elasticity: float) -> None:
    assert model.survival(2) == pytest.approx(survival)
    assert model.log_survival(2) == pytest.approx(math.log(survival))
    assert model.hazard(2) == pytest.approx(hazard)
    assert model.elasticity(2) == pytest.approx(elasticity)
    assert model.elasticity(0) == 0
    values = [model.survival(2), model.hazard(2), model.elasticity(2), model.demand_ratio(2, 3)]
    json.dumps(values, allow_nan=False)


def test_uniform_zero_demand_boundary() -> None:
    model = Uniform(upper=10)
    np.testing.assert_array_equal(model.survival([10, 11]), [0, 0])
    assert model.log_survival(10) == -math.inf
    np.testing.assert_allclose(model.demand_ratio(8, [9, 10, 11]), [0.5, 0, 0])
    with pytest.raises(ValueError, match="from_price"):
        model.demand_ratio([9, 10], 5)
    with pytest.raises(ValueError, match="upper"):
        model.hazard(10)
    with pytest.raises(ValueError, match="upper"):
        model.elasticity([1, 11])


def test_pareto_plateau_and_right_derivative() -> None:
    model = Pareto(shape=2, minimum=5)
    np.testing.assert_allclose(model.survival([0, 4, 5, 10]), [1, 1, 1, 0.25])
    np.testing.assert_allclose(model.hazard([0, 4, 5, 10]), [0, 0, 0.4, 0.2])
    np.testing.assert_allclose(model.elasticity([0, 4, 5, 10]), [0, 0, -2, -2])
    assert model.demand_ratio(1, 10) == pytest.approx(0.25)


@pytest.mark.parametrize("distribution", [Weibull, LogLogistic])
@pytest.mark.parametrize(("shape", "hazard"), [(0.5, math.inf), (1, 0.5), (1.5, 0)])
def test_right_limits(
    distribution: type[Weibull | LogLogistic], shape: float, hazard: float
) -> None:
    model = distribution(shape=shape, scale=2)
    assert model.survival(0) == 1
    assert model.hazard(0) == hazard
    assert model.elasticity(0) == 0


@pytest.mark.parametrize("invalid", [0, -1, math.nan, math.inf, -math.inf, True])
def test_positive_parameters(invalid: float) -> None:
    with pytest.raises(ValueError, match="upper"):
        Uniform(upper=invalid)
    with pytest.raises(ValueError, match="minimum"):
        Pareto(shape=1, minimum=invalid)
    with pytest.raises(ValueError, match="shape"):
        Pareto(shape=invalid, minimum=1)
    with pytest.raises(ValueError, match="scale"):
        Logistic(location=-2, scale=invalid)
    for cls in (Weibull, LogLogistic):
        with pytest.raises(ValueError, match="shape"):
            cls(shape=invalid, scale=1)
        with pytest.raises(ValueError, match="scale"):
            cls(shape=1, scale=invalid)


@pytest.mark.parametrize("invalid", [math.nan, math.inf, -math.inf, True])
def test_invalid_location(invalid: float) -> None:
    with pytest.raises(ValueError, match="location"):
        Logistic(location=invalid, scale=2)


def test_logistic_tails() -> None:
    model = Logistic(location=-1, scale=1)
    assert model.survival(0) == pytest.approx(1 / (1 + math.e))
    assert model.survival(1000) == 0
    assert model.log_survival(1000) == pytest.approx(-1001)
    assert model.demand_ratio(1000, 1001) == pytest.approx(1 / math.e)
    assert Logistic(location=1000, scale=1).hazard(0) == 0


def test_log_logistic_does_not_overflow_at_high_prices() -> None:
    model = LogLogistic(shape=4, scale=1)
    assert model.log_survival(1e100) == pytest.approx(-400 * math.log(10))
    assert model.elasticity(1e100) == pytest.approx(-4)
    assert model.demand_ratio(1e100, 2e100) == pytest.approx(1 / 16)
    steep = LogLogistic(shape=1e15, scale=1)
    assert steep.hazard(1e14) == pytest.approx(10)


def test_weibull_and_exponential_agree_at_unit_shape() -> None:
    model = Weibull(shape=1, scale=2)
    reference = Exponential(rate=0.5)
    prices = np.array([0, 1, 2, 10, 2000])
    np.testing.assert_allclose(model.survival(prices), reference.survival(prices))
    np.testing.assert_allclose(model.hazard(prices), reference.hazard(prices))
    np.testing.assert_allclose(model.elasticity(prices), reference.elasticity(prices))
    assert model.demand_ratio(2000, 2001) == pytest.approx(math.exp(-0.5))


MODELS = [
    Exponential(rate=0.5),
    Uniform(upper=10),
    Pareto(shape=2, minimum=1),
    Logistic(location=3, scale=2),
    Weibull(shape=1.5, scale=2),
    LogLogistic(shape=1.5, scale=2),
]


@pytest.mark.parametrize("model", MODELS)
def test_price_contract_and_broadcasting(model: Model) -> None:
    start = np.array([[1], [2]])
    end = np.array([2, 3, 4])
    ratio = model.demand_ratio(start, end)
    np.testing.assert_allclose(ratio, np.asarray(model.survival(end)) / model.survival(start))
    assert np.asarray(model.hazard([])).size == 0
    with pytest.raises(ValueError, match="price"):
        model.log_survival([1, -1])
    with pytest.raises(ValueError, match="price"):
        model.hazard(math.nan)
    with pytest.raises(ValueError, match="price"):
        model.elasticity(math.inf)
    with pytest.raises(ValueError, match="from_price"):
        model.demand_ratio(-1, 2)
    with pytest.raises(ValueError, match="to_price"):
        model.demand_ratio(2, False)


@given(model=st.sampled_from(MODELS), price=st.floats(1.1, 8))
def test_derivative_and_monotonicity(model: Model, price: float) -> None:
    assert 0 <= model.survival(price + 1) <= model.survival(price) <= 1
    assert model.demand_ratio(price, price) == 1
    assert model.elasticity(price) == pytest.approx(-price * model.hazard(price))
    step = 1e-5
    upper = math.log(float(model.survival(price * math.exp(step))))
    lower = math.log(float(model.survival(price * math.exp(-step))))
    assert model.elasticity(price) == pytest.approx((upper - lower) / (2 * step), abs=1e-8)


def test_uniform_resolves_the_last_price_before_cutoff() -> None:
    model = Uniform(upper=100)
    price = np.nextafter(100.0, 0)
    assert model.survival(price) == pytest.approx((100 - price) / 100, rel=1e-12, abs=0)
    assert model.log_survival(1e-23) == pytest.approx(-1e-25, rel=1e-12, abs=0)


@pytest.mark.parametrize("distribution", [Weibull, LogLogistic])
def test_tiny_price_preserves_hazard(distribution: type[Weibull | LogLogistic]) -> None:
    model = distribution(shape=2, scale=1)
    assert model.hazard(1e-200) == pytest.approx(2e-200, rel=1e-12, abs=0)


def test_close_prices_in_the_tail() -> None:
    assert Logistic(location=-1e20, scale=1).demand_ratio(10, 11) == pytest.approx(1 / math.e)
    model = Weibull(shape=1, scale=1)
    assert model.demand_ratio(1e15, 1e15 + 1) == pytest.approx(1 / math.e)
    assert model.demand_ratio(0, 0) == 1
    assert model.demand_ratio(0, 1) == pytest.approx(1 / math.e)
    assert model.demand_ratio(1, 0) == pytest.approx(math.e)
    assert Weibull(shape=2, scale=1e8).demand_ratio(1e15, 1e15 + 1) == pytest.approx(
        math.exp(-0.2)
    )


@pytest.mark.parametrize(
    "model",
    [LogLogistic(shape=1e15, scale=1), Pareto(shape=1e15, minimum=1)],
)
def test_power_law_tail_close_prices(model: Model) -> None:
    assert model.demand_ratio(1e15 + 1, 1e15) == pytest.approx(math.e)


@pytest.mark.parametrize(
    ("units", "cents"),
    [
        (Uniform(upper=10), Uniform(upper=1000)),
        (Exponential(rate=0.5), Exponential(rate=0.005)),
        (Pareto(shape=2, minimum=1), Pareto(shape=2, minimum=100)),
        (Logistic(location=3, scale=2), Logistic(location=300, scale=200)),
        (Weibull(shape=1.5, scale=2), Weibull(shape=1.5, scale=200)),
        (LogLogistic(shape=1.5, scale=2), LogLogistic(shape=1.5, scale=200)),
    ],
)
def test_unit_conversion(units: Model, cents: Model) -> None:
    prices = np.array([0.5, 1, 2, 4, 8])
    np.testing.assert_allclose(units.elasticity(prices), cents.elasticity(100 * prices))
    np.testing.assert_allclose(units.survival(prices), cents.survival(100 * prices))
    np.testing.assert_allclose(
        units.demand_ratio(2, prices), cents.demand_ratio(200, 100 * prices)
    )
