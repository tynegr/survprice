"""User warnings and serializable provenance for single and shared fits."""

import json
import warnings

import pandas as pd
import pytest

from survprice import (
    IsotonicWarning,
    LimitedPriceDataWarning,
    PriceSurvival,
    ZeroSalesWarning,
    compare_distributions,
)
from survprice.distributions import Exponential, Pareto, Weibull


def test_reversal_and_ordinary_pooling():
    data = pd.DataFrame({"p": [100, 110, 120, 130], "q": [20, 40, 60, 30]})
    with pytest.warns(IsotonicWarning, match="only after") as caught:
        fit = PriceSurvival().fit(data, price="p", quantity="q")
    assert len(caught) == 1
    assert caught[0].filename == __file__
    assert fit.elasticity(110) == pytest.approx(-0.94935084)
    report = json.loads(json.dumps(fit.summary(), allow_nan=False))
    assert report["warnings"] == [
        dict(
            code="isotonic_reversal", message=str(caught[0].message), affected_prices=[100, 120]
        )
    ]
    ordinary = data.assign(q=[80, 25, 40, 20])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        clean = PriceSurvival().fit(ordinary, price="p", quantity="q")
    assert clean.summary()["warnings"] == []


@pytest.mark.parametrize("monotonic", [True, False])
def test_zero_counts_and_exclusions(monotonic):
    data = pd.DataFrame({"p": [1, 2, 3, 4], "q": [0, 100, 60, 0], "days": [1, 5, 5, 5]})
    model = PriceSurvival(min_exposure=2, monotonic=monotonic)
    with pytest.warns(ZeroSalesWarning, match="poisson"):
        fit = model.fit(data, price="p", quantity="q", exposure="days")
    report = json.loads(json.dumps(fit.summary(), allow_nan=False))
    assert report["warnings"][0]["affected_prices"] == [4]
    assert report["warnings"][0]["code"] == "zero_sales"
    assert report["excluded_prices"] == [1]
    assert report["zero_sales_prices"] == [4]
    assert report["method"] == "log_ls"
    assert report["monotonic"] is monotonic
    assert report["min_exposure"] == 2
    assert report["log_floor"] == 1e-6
    assert report["columns"]["exposure"] == "days"
    assert not report["bootstrap_available"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        counts = PriceSurvival(method="poisson", min_exposure=2).fit(
            data, price="p", quantity="q", exposure="days"
        )
    assert counts.summary()["warnings"] == []
    assert counts.summary()["log_floor"] is None
    assert counts.summary()["zero_sales_prices"] == [4]


def test_parameter_provenance_and_report_isolation():
    data = pd.DataFrame({"p": [1, 2, 3], "q": [9, 6, 4]})
    fit = PriceSurvival().fit(data, price="p", quantity="q")
    fixed = PriceSurvival(distribution=Exponential(**fit.params), binning="auto").fit(
        data, price="p", quantity="q"
    )
    assert fit.params == fixed.params
    assert fit.summary()["estimated_params"] == fit.params == fixed.summary()["fixed_params"]
    assert fit.summary()["fixed_params"] == fixed.summary()["estimated_params"] == {}
    assert fixed.summary()["binning"] == "auto"
    assert fit.summary()["min_exposure"] is None
    pareto = PriceSurvival(distribution=Pareto()).fit(data, price="p", quantity="q")
    assert pareto.summary()["derived_params"] == {"minimum": 1.0}
    assert pareto.summary()["fixed_params"] == {}
    report = pareto.summary()
    assert isinstance(report["columns"], dict)
    report["columns"].clear()
    assert pareto.summary()["columns"]


@pytest.mark.parametrize("method", ["log_ls", "poisson"])
def test_warnings_do_not_depend_on_python_filter_or_number_of_families(method):
    data = pd.DataFrame({"p": [10, 20], "q": [12, 4]})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = PriceSurvival(method=method).fit(data, price="p", quantity="q")
    with pytest.warns(LimitedPriceDataWarning, match="degrees of freedom") as caught:
        comparison = compare_distributions(
            data,
            price="p",
            quantity="q",
            method=method,
            distributions=[Exponential(), Pareto(), Weibull()],
        )
    assert len(caught) == 1
    assert caught[0].filename == __file__
    assert list(comparison.errors) == ["weibull"]
    assert fit.summary()["warnings"]
    for result in comparison.results.values():
        assert result.summary()["warnings"] == fit.summary()["warnings"]
