import json
import math

import numpy as np
import pandas as pd
import pytest

from survprice import (
    ExtrapolationWarning,
    LimitedPriceDataWarning,
    PriceSurvival,
    compare_distributions,
)
from survprice.distributions import Exponential, Logistic, Pareto, Uniform, Weibull


@pytest.fixture
def sales() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "p": [40, 60, 80, 100, 120, 140, 160],
            "q": [190, 176, 146, 100, 54, 24, 10],
            "days": [2] * 7,
        }
    )


def test_default_comparison(sales: pd.DataFrame) -> None:
    original = sales.copy()
    comparison = compare_distributions(sales, price="p", quantity="q", exposure="days")
    names = ["uniform", "exponential", "pareto", "logistic", "weibull", "log_logistic"]
    assert list(comparison.results) == names
    assert not comparison.errors
    summary = comparison.summary(price=100)
    assert summary.index.name == "distribution"
    assert list(summary.index) == names
    assert summary["n_free_params"].tolist() == [1, 1, 1, 2, 2, 2]
    assert summary["error"].isna().all()
    assert summary["price"].tolist() == [100] * 6
    scalar = comparison.elasticity(100)
    json.dumps(scalar, allow_nan=False)
    grid = np.array([[60, 80], [100, 120]])
    multiple = comparison.elasticity(grid)
    for name, result in comparison.results.items():
        assert summary.at[name, "params"] == result.params
        assert summary.at[name, "fit_r2"] == result.diagnostics.fit_r2
        assert summary.at[name, "elasticity"] == scalar[name] == result.elasticity(100)
        np.testing.assert_array_equal(multiple[name], result.elasticity(grid))
    pd.testing.assert_frame_equal(sales, original)


def test_default_comparison_keeps_all_prices_and_allows_auto() -> None:
    prices = np.arange(100, 190, 10)
    data = pd.DataFrame({"p": prices, "q": 200 - prices, "days": 2})
    models = [Exponential(), Pareto()]
    default = compare_distributions(
        data, price="p", quantity="q", exposure="days", distributions=models
    )
    auto = compare_distributions(
        data, price="p", quantity="q", exposure="days", distributions=models, binning="auto"
    )

    for name in ("exponential", "pareto"):
        np.testing.assert_array_equal(default.results[name].curve.price, prices)
        assert auto.results[name].diagnostics.n_valid_bins == 8


@pytest.mark.parametrize("monotonic", [True, False])
def test_comparison_matches_individual_fits(monotonic: bool) -> None:
    data = pd.DataFrame(
        {
            "price": [120, 120, 120, 99, 100, 101, 140, 140, 140, 180, 180, 160, 160, 160, 160],
            "total": [22, 23, 25, 60, 30, 30, 30, 31, 29, 1, 2, 9, 1, 12, 8],
            "week": [4, 5, 6, 1, 2, 3, 7, 8, 9, 13, 14, 10, 10, 11, 12],
        }
    )
    models = [Weibull(shape=1), Pareto(minimum=90), Exponential()]
    comparison = compare_distributions(
        data,
        price="price",
        quantity="total",
        time="week",
        distributions=models,
        binning="uniform",
        n_bins=5,
        min_exposure=3,
        monotonic=monotonic,
    )
    assert list(comparison.results) == ["weibull", "pareto", "exponential"]
    for result, model in zip(comparison.results.values(), models, strict=True):
        expected = PriceSurvival(
            distribution=model, binning="uniform", n_bins=5, min_exposure=3, monotonic=monotonic
        ).fit(data, price="price", quantity="total", time="week")
        pd.testing.assert_frame_equal(result.curve, expected.curve)
        assert result.params == pytest.approx(expected.params)
        assert result.diagnostics == expected.diagnostics
        assert result.price_range == (100, 160)
        np.testing.assert_array_equal(result.curve.exposure, [3, 3, 3, 3, 2])
    comparison.results["weibull"].curve.loc[0, "price"] = -1
    assert comparison.results["pareto"].curve.loc[0, "price"] == 100


def test_two_prices_and_partial_failures() -> None:
    data = pd.DataFrame({"p": [10, 20], "q": [80, 40]})
    with pytest.warns(LimitedPriceDataWarning):
        comparison = compare_distributions(
            data,
            price="p",
            quantity="q",
            min_exposure=1,
            distributions=[Weibull(), Pareto(), Uniform(15), Exponential(math.log(2) / 10)],
        )
    assert list(comparison.results) == ["pareto", "exponential"]
    assert list(comparison.errors) == ["weibull", "uniform"]
    assert "3 eligible" in comparison.errors["weibull"]
    assert "upper" in comparison.errors["uniform"]
    assert comparison.elasticity(10) == pytest.approx(
        {"pareto": -1, "exponential": -math.log(2)}
    )
    table = comparison.summary(price=10)
    assert list(table.index) == ["weibull", "pareto", "uniform", "exponential"]
    assert table["n_free_params"].tolist() == [2, 1, 0, 0]
    assert (
        table.loc[["weibull", "uniform"], ["fit_r2", "params", "elasticity"]].isna().all().all()
    )
    assert table.at["weibull", "error"] == comparison.errors["weibull"]
    assert table.at["pareto", "fit_r2"] == pytest.approx(1)
    assert table.at["exponential", "fit_r2"] == pytest.approx(1)
    assert "elasticity" not in comparison.summary()
    encoded = table.reset_index().to_json(orient="records")
    assert encoded is not None
    records = json.loads(encoded)
    assert records[0]["fit_r2"] is None
    assert records[1]["params"] == {"shape": 1.0, "minimum": 10.0}


def test_evaluation_respects_price_domains(sales: pd.DataFrame) -> None:
    comparison = compare_distributions(
        sales, price="p", quantity="q", exposure="days", distributions=[Uniform(200), Pareto()]
    )
    with pytest.warns(ExtrapolationWarning, match="outside"):
        assert comparison.elasticity(170)["pareto"] < 0
    with pytest.warns(ExtrapolationWarning), pytest.raises(ValueError, match="upper"):
        comparison.summary(price=200)
    with pytest.raises(ValueError, match="nonnegative"):
        comparison.elasticity(-1)
    with pytest.raises(ValueError, match="finite real"):
        comparison.summary(price=math.nan)


@pytest.mark.parametrize(
    ("models", "message"),
    [
        ([], "at least one"),
        ([Exponential(), Exponential(0.5)], "duplicate|once"),
        ([Exponential(), "weibull"], "instance"),
    ],
)
def test_invalid_candidates(sales: pd.DataFrame, models, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        compare_distributions(sales, price="p", quantity="q", distributions=models)


def test_invalid_shared_inputs(sales: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="missing"):
        compare_distributions(sales, price="p", quantity="missing")
    with pytest.raises(ValueError, match="min_exposure"):
        compare_distributions(sales, price="p", quantity="q", min_exposure=-1)


def test_all_candidates_failed() -> None:
    with pytest.raises(ValueError, match=r"weibull.*3 eligible.*logistic.*3 eligible"):
        compare_distributions(
            pd.DataFrame({"p": [10, 20], "q": [80, 40]}),
            price="p",
            quantity="q",
            min_exposure=1,
            distributions=[Weibull(), Logistic()],
        )


def test_comparison_includes_one_row_per_price_by_default():
    data = pd.DataFrame({"p": [1, 2, 3], "q": [8, 6, 2], "t": [0.1, 2, 2]})
    default = compare_distributions(
        data, price="p", quantity="q", exposure="t", distributions=[Exponential()]
    )
    with pytest.warns(LimitedPriceDataWarning):
        filtered = compare_distributions(
            data,
            price="p",
            quantity="q",
            exposure="t",
            distributions=[Exponential()],
            min_exposure=2,
        )
    assert default.results["exponential"].price_range == (1, 3)
    assert filtered.results["exponential"].price_range == (2, 3)
