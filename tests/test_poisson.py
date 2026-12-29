"""Known-answer and independent likelihood checks for the count estimator."""

import json
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize_scalar
from scipy.stats import poisson

from survprice import PriceSurvival, ZeroSalesWarning, compare_distributions
from survprice.distributions import Exponential, Logistic, LogLogistic, Pareto, Uniform, Weibull


@pytest.fixture
def pizza():
    return pd.DataFrame({"p": [300, 400, 500, 600, 700], "y": [100, 60, 70, 20, 0], "days": 5})


def fit(data, model=None, **options):
    if model is None:
        model = Exponential()
    estimator = PriceSurvival(method="poisson", distribution=model, **options)
    return estimator.fit(data, price="p", quantity="y", exposure="days")


def test_defaults_and_validation(pizza):
    assert PriceSurvival().monotonic is True
    assert PriceSurvival(method="poisson").monotonic is False
    with pytest.warns(ZeroSalesWarning):
        original = PriceSurvival().fit(pizza, price="p", quantity="y", exposure="days")
    with pytest.warns(ZeroSalesWarning):
        explicit = PriceSurvival(method="log_ls", monotonic=True).fit(
            pizza, price="p", quantity="y", exposure="days"
        )
    assert original.params == explicit.params
    assert original.diagnostics == explicit.diagnostics
    assert original.diagnostics.fit_r2 is not None
    assert original.diagnostics.log_likelihood is None
    with pytest.raises(ValueError, match="monotonic"):
        fit(pizza, monotonic=True)
    with pytest.raises(ValueError, match="monotonic"):
        compare_distributions(pizza, price="p", quantity="y", method="poisson", monotonic=True)
    # Integer bin totals cannot conceal fractional input observations.
    fractional = pd.DataFrame({"p": [1, 1, 2], "y": [0.5, 2.5, 1.0], "days": 2.5})
    with pytest.raises(ValueError, match="integer"):
        fit(fractional)


def test_pizza_counts_unchanged(pizza):
    original = pizza.copy()
    result = fit(pizza)
    pd.testing.assert_frame_equal(pizza, original)
    np.testing.assert_array_equal(result.curve.quantity, pizza.y)
    np.testing.assert_allclose(result.curve.isotonic_survival, [1, 0.65, 0.65, 0.2, 0])
    assert result.params == fit(pizza, monotonic=False).params
    assert result.elasticity(500) == pytest.approx(-2.6872992464)
    assert result.demand_ratio(500, 550) == pytest.approx(0.76434966)
    assert result.diagnostics.fit_r2 is None
    assert result.diagnostics.method == "poisson"
    assert result.diagnostics.deviance == pytest.approx(49.288839)
    summary = json.loads(json.dumps(result.summary(), allow_nan=False))
    assert summary["diagnostics"]["aic"] == pytest.approx(76.599247)
    assert fit(pizza.assign(y=[100, 60, 70, 20, 1])).elasticity(500) == pytest.approx(
        -2.64598688
    )


@pytest.mark.parametrize(
    ("family", "truth", "free"),
    [
        (Exponential(), Exponential(0.012), 1),
        (Exponential(0.012), Exponential(0.012), 0),
        (Pareto(minimum=80), Pareto(2, 80), 1),
        (Uniform(), Uniform(240), 1),
        (Uniform(240), Uniform(240), 0),
        (Logistic(), Logistic(95, 18), 2),
        (Logistic(location=95), Logistic(95, 18), 1),
        (Logistic(scale=18), Logistic(95, 18), 1),
        (Weibull(), Weibull(1.7, 115), 2),
        (Weibull(shape=1.7), Weibull(1.7, 115), 1),
        (Weibull(scale=115), Weibull(1.7, 115), 1),
        (LogLogistic(), LogLogistic(2.4, 115), 2),
        (LogLogistic(shape=2.4), LogLogistic(2.4, 115), 1),
        (LogLogistic(scale=115), LogLogistic(2.4, 115), 1),
    ],
)
@pytest.mark.parametrize("low", [0, 40])
def test_known_means_with_unequal_exposure(family, truth, free, low):
    p = np.arange(low, 201, 10)
    y = np.arange(80, 80 + len(p))
    data = pd.DataFrame({"p": p, "y": y, "days": y / truth.survival(p)})
    model = fit(data, family)
    assert model.params == pytest.approx(asdict(truth), rel=2e-6)
    assert model.diagnostics.deviance == pytest.approx(0, abs=1e-8)
    ll = poisson.logpmf(y, y).sum()
    assert model.diagnostics.log_likelihood == pytest.approx(ll)
    assert model.diagnostics.aic == pytest.approx(2 * (1 + free - ll))
    np.testing.assert_allclose(model.elasticity(p), truth.elasticity(p), rtol=3e-6)
    json.dumps(model.summary(), allow_nan=False)


@pytest.mark.parametrize(
    "family", [Exponential(), Pareto(), Uniform(), Weibull(), Logistic(), LogLogistic()]
)
def test_likelihood_against_poisson_pmf_and_invariants(family):
    p = np.arange(40, 161, 20)
    days = np.array([5, 3, 4, 8, 2, 6, 3])
    y = days * np.array([190, 176, 146, 100, 54, 24, 10])
    data = pd.DataFrame({"p": p, "days": days, "y": y})
    fitted = fit(data, family)
    relative = fitted.survival(p)
    mu = y.sum() * days * relative / (days @ relative)
    ll = poisson.logpmf(y, mu).sum()
    assert fitted.diagnostics.log_likelihood == pytest.approx(ll)
    assert fitted.diagnostics.deviance == pytest.approx(2 * (poisson.logpmf(y, y).sum() - ll))
    # No extra weight from multiplying every exposure by the same factor.
    scaled = fit(data.assign(p=100 * p, days=10 * days), family)
    np.testing.assert_allclose(fitted.elasticity(p), scaled.elasticity(100 * p), rtol=1e-5)
    assert fitted.diagnostics.log_likelihood == pytest.approx(scaled.diagnostics.log_likelihood)
    assert mu.sum() == pytest.approx(y.sum())


def test_independent_likelihood_optimum_and_repeated_prices(pizza):
    data = pizza.assign(days=[5, 3, 6, 4, 2])
    p, y, t = map(np.asarray, (data.p, data.y, data.days))

    def loss(rate):
        weights = t * np.exp(-rate * p)
        return -poisson.logpmf(y, y.sum() * weights / weights.sum()).sum()

    ref = minimize_scalar(loss, bounds=(0, 0.1), method="bounded", options={"xatol": 1e-13})
    result = fit(data)
    assert result.params["rate"] == pytest.approx(ref.x, rel=1e-6)
    assert result.diagnostics.log_likelihood == pytest.approx(-ref.fun)
    daily = data.loc[data.index.repeat(data.days)].copy()
    daily["y"] = daily.y * (~daily.index.duplicated())
    daily["week"] = daily.groupby("p").cumcount()
    for kwargs in [{}, {"time": "week"}]:
        pooled = PriceSurvival(method="poisson").fit(daily, price="p", quantity="y", **kwargs)
        assert pooled.params == pytest.approx(result.params)
        assert pooled.diagnostics.deviance == pytest.approx(result.diagnostics.deviance)
    excluded = pd.concat([data, pd.DataFrame({"p": [100], "y": [999], "days": [1]})])
    assert fit(excluded, min_exposure=2).params == pytest.approx(result.params)


def test_compare_and_inspect_support(pizza):
    comparison = compare_distributions(
        pizza, price="p", quantity="y", exposure="days", method="poisson"
    )
    assert set(comparison.results) == {"exponential", "pareto", "uniform", "weibull"}
    assert set(comparison.errors) == {"logistic", "log_logistic"}
    assert all("step" in error for error in comparison.errors.values())
    summary = comparison.summary(price=500)
    assert summary.at["pareto", "elasticity"] == pytest.approx(-2.226233758)
    assert summary.at["weibull", "elasticity"] == pytest.approx(-2.109342, abs=1e-5)
    assert summary.at["weibull", "deviance"] == pytest.approx(9.677007)
    for name, res in comparison.results.items():
        assert summary.at[name, "aic"] == res.diagnostics.aic
        assert summary.at[name, "log_likelihood"] == res.diagnostics.log_likelihood
    encoded = summary.to_json()
    assert encoded is not None
    assert json.loads(encoded)["deviance"]["logistic"] is None
    uniform = comparison.results["uniform"]
    assert uniform.params == {"upper": 700}
    assert uniform.survival(700) == 0
    assert np.isnan(uniform.curve.elasticity.iloc[-1])
    assert np.isnan(comparison.summary(price=700).at["uniform", "elasticity"])
    assert comparison.elasticity(500)["uniform"] == pytest.approx(-2.5)


def test_uniform_interior_below_zero_tail():
    data = pd.DataFrame({"p": [0, 1, 2, 3, 4], "y": [5, 3, 1, 0, 0], "days": 2})
    model = fit(data, Uniform())
    assert model.params["upper"] == pytest.approx(2.5)
    assert model.diagnostics.deviance == pytest.approx(0)
    assert model.diagnostics.log_likelihood == pytest.approx(
        poisson.logpmf(data.y, data.y).sum()
    )


@pytest.mark.parametrize(
    ("family", "prices", "counts", "reason"),
    [
        (Exponential(), [1, 2], [0, 0], "positive sales"),
        (Exponential(), [1, 2], [2, 2], "Flat demand"),
        (Exponential(), [1, 2], [1, 2], "flat"),
        (Uniform(), [1, 2], [1, 2], "flat"),
        (Uniform(), [300, 400, 500, 600, 700], [44, 55, 48, 51, 46], "flat"),
        (Uniform(2), [1, 2], [2, 1], "upper"),
        (Pareto(minimum=10), [1, 2], [3, 1], "Pareto tail"),
        (Pareto(minimum=2), [1, 2, 3], [3, 1, 0], "infinite slope"),
        (Exponential(), [1, 2], [4, 0], "lowest price"),
        (Weibull(), [1, 2], [2, 1], "3 eligible"),
        (Weibull(), [1, 2, 4, 8], [8, 4, 2, 1], "Pareto limit"),
        (LogLogistic(), [1, 2, 4, 8], [8, 4, 2, 1], "Pareto limit"),
        (Logistic(), [1, 2, 3, 4], [8, 4, 2, 1], "Exponential limit"),
        (Logistic(), [1, 2, 3, 4], [1, 2, 3, 4], "flat"),
        (Logistic(location=1e9), [1, 2], [2, 1], "finite parameters"),
        (Weibull(shape=1), [1, 2, 3], [1, 2, 3], "finite parameters"),
    ],
)
def test_failed_fits_have_explicit_reasons(family, prices, counts, reason):
    data = pd.DataFrame({"p": prices, "y": counts, "days": 2})
    with pytest.raises(ValueError, match=reason):
        fit(data, family)


def test_zero_eligible_sales_and_all_failures(pizza):
    with pytest.raises(ValueError, match="eligible bins"):
        fit(pizza.assign(y=[2, 0, 0, 0, 0], days=[1, 2, 2, 2, 2]), min_exposure=2)
    with pytest.raises(ValueError, match="No distribution could be fitted"):
        compare_distributions(
            pizza.assign(y=[1, 1, 1, 1, 1]),
            price="p",
            quantity="y",
            exposure="days",
            method="poisson",
        )


def test_near_pareto_unrepresentable_scale(pizza):
    with pytest.raises(ValueError, match="numerical range"):
        fit(pizza.assign(y=[100, 63, 37, 32, 22]), Weibull())


@pytest.mark.parametrize("converged", [True, False])
def test_unconverged_or_nonstationary_solutions(pizza, monkeypatch, converged):
    result = SimpleNamespace(success=converged, fun=0.0, x=(1.0, 1.0), jac=np.ones(2))
    monkeypatch.setattr("survprice._poisson_shapes.minimize", lambda *a, **kw: result)
    with pytest.raises(ValueError, match="finite parameters"):
        fit(pizza, Weibull())


def test_failed_partial_optimization(pizza, monkeypatch):
    result = SimpleNamespace(success=False)
    monkeypatch.setattr("survprice._poisson_shapes.minimize_scalar", lambda *a, **kw: result)
    with pytest.raises(ValueError, match="finite parameters"):
        fit(pizza, Weibull(shape=1))


def test_zero_at_one_price_does_not_impose_a_cutoff(pizza):
    data = pizza.assign(y=[16, 0, 9, 6, 2])
    direct = fit(data)
    fixed_shape = fit(data, Weibull(shape=1))
    assert direct.survival(400) > 0
    assert direct.elasticity(500) == pytest.approx(fixed_shape.elasticity(500), rel=2e-6)
    np.testing.assert_allclose(direct.diagnostics.deviance, fixed_shape.diagnostics.deviance)


def test_poisson_plots_include_true_zero_and_stop_at_cutoff(pizza):
    plt = pytest.importorskip("matplotlib.pyplot")
    model = fit(pizza, Uniform())
    comparison = compare_distributions(
        pizza, price="p", quantity="y", exposure="days", method="poisson"
    )
    for fig in [model.plot(), comparison.plot()]:
        fig.canvas.draw()
        plt.close(fig)
    ax = model.plot_survival()
    assert "Isotonic (diagnostic)" in [line.get_label() for line in ax.lines]
    plt.close(ax.figure)
