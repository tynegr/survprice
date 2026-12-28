import math

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from survprice.distributions import Exponential


def test_known_answers() -> None:
    model = Exponential(rate=0.01)
    assert model.survival(0) == 1
    assert model.elasticity(0) == 0
    assert model.survival(100) == pytest.approx(math.exp(-1))
    assert model.log_survival(100) == -1
    assert model.hazard(100) == 0.01
    assert model.elasticity(100) == -1
    assert model.demand_ratio(100, 110) == pytest.approx(math.exp(-0.1))


def test_vector_prices_and_broadcasting() -> None:
    model = Exponential(rate=0.5)
    prices = np.array([0, 1, 2])
    np.testing.assert_allclose(model.survival(prices), [1, math.exp(-0.5), math.exp(-1)])
    np.testing.assert_allclose(model.log_survival(prices), [0, -0.5, -1])
    np.testing.assert_allclose(model.elasticity(prices), [0, -0.5, -1])
    np.testing.assert_allclose(model.hazard(prices), [0.5] * 3)
    np.testing.assert_allclose(model.demand_ratio(0, prices), model.survival(prices))
    np.testing.assert_allclose(model.demand_ratio(prices, 0), 1 / np.exp(-0.5 * prices))
    assert np.asarray(model.survival([])).size == 0


@pytest.mark.parametrize("rate", [0, -1, math.nan, math.inf, -math.inf, True])
def test_invalid_rate(rate: float) -> None:
    with pytest.raises(ValueError, match="rate"):
        Exponential(rate=rate)


@pytest.mark.parametrize("price", [-1, math.nan, math.inf, -math.inf, True])
def test_invalid_price(price: float) -> None:
    model = Exponential(rate=1)
    with pytest.raises(ValueError, match="price"):
        model.survival(price)
    with pytest.raises(ValueError, match="to_price"):
        model.demand_ratio(1, price)
    with pytest.raises(ValueError, match="from_price"):
        model.demand_ratio(price, 1)


def test_tail_and_overflow() -> None:
    model = Exponential(rate=1)
    assert model.survival(1000) == 0
    assert model.demand_ratio(1000, 1001) == pytest.approx(math.exp(-1))
    with pytest.raises(FloatingPointError):
        model.demand_ratio(1000, 0)
    with pytest.raises(FloatingPointError):
        Exponential(rate=1e308).elasticity(10)


@given(rate=st.floats(0.001, 0.1), price=st.floats(1, 1000))
@example(rate=0.1, price=902.7700174791419)
def test_model_invariants(rate: float, price: float) -> None:
    model = Exponential(rate=rate)
    assert 0 <= model.survival(price + 1) <= model.survival(price) <= 1
    assert model.demand_ratio(price, price) == 1
    assert model.elasticity(price) == -price * model.hazard(price)
    assert Exponential(rate=rate / 100).elasticity(price * 100) == pytest.approx(
        model.elasticity(price)
    )
    # Log survival is linear in price, so a wider step reduces cancellation without bias.
    step = 1 / 128
    upper = math.log(float(model.survival(price * (1 + step))))
    lower = math.log(float(model.survival(price * (1 - step))))
    assert model.elasticity(price) == pytest.approx((upper - lower) / (2 * step), abs=1e-9)


@pytest.mark.parametrize("rate", [np.uint64(1), np.int64(1), np.float32(1)])
def test_numpy_rate_returns_plain_scalar(rate: float) -> None:
    model = Exponential(rate=rate)
    assert model.elasticity(1) == -1.0
    assert isinstance(model.elasticity(1), float)
