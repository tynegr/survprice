# SurvPrice

SurvPrice is a Python library for analysts and AI agents exploring how demand
changes with price. It uses survival functions to compute price elasticity
and compare two prices.

## Estimate elasticity from historical sales

Run the examples with `uv run python` from this checkout. Each row below
contains total units sold while a price was available for a given number
of days.

```pycon
>>> import pandas as pd
>>> from survprice import PriceSurvival
>>> data = pd.DataFrame(
...     {
...         "price": [100, 110, 120, 130],
...         "sales": [240, 100, 240, 60],
...         "days": [3, 4, 6, 3],
...     }
... )
>>> result = PriceSurvival().fit(data, price="price", quantity="sales", exposure="days")
>>> round(result.elasticity(110), 2)
-4.35
>>> round(result.demand_ratio(110, 120), 4)
0.6735
>>> result.curve["isotonic_survival"].round(3).tolist()
[1.0, 0.425, 0.425, 0.25]

```

At 110 the estimated local elasticity is −4.35. A move from 110 to 120
leaves about 67.35% of demand under this fitted exponential model.
These synthetic observations illustrate the method. Historical price
differences alone cannot establish a causal effect.

Use `time="week"` to count distinct periods per price bin, or omit both
time and exposure when rows cover equal periods. By default a bin needs
two exposure units. Inspect `result.curve` to see which bins qualified,
`result.params` for the estimates and `result.summary()` for a JSON-ready
report.

Choose any of the six families below. Omit a parameter to estimate it,
or supply a value to hold it fixed. For example,
`PriceSurvival(distribution=Weibull(shape=1.5))` estimates only the scale.
See the [estimation guide](docs/estimation.md) for grouping, weighted
isotonic regression, the log-scale fit and model limitations.

## Compare distribution assumptions

How sensitive is the estimate to the shape of the demand curve?
`compare_distributions` prepares the data once and fits all six families
by default. Use `distributions` to choose a subset. This example reuses
the sales table above.

```pycon
>>> from survprice import compare_distributions
>>> from survprice.distributions import Exponential, Pareto
>>> comparison = compare_distributions(
...     data,
...     price="price",
...     quantity="sales",
...     exposure="days",
...     distributions=[Exponential(), Pareto()],
... )
>>> table = comparison.summary(price=110)
>>> table["elasticity"].round(2).to_dict()
{'exponential': -4.35, 'pareto': -4.54}
>>> comparison.results["pareto"].price_range
(100.0, 130.0)

```

The table includes each model's parameter values, number of free parameters,
weighted log-scale R² and any fitting error. Read `comparison.errors` before
reporting `comparison.elasticity([110, 120])`, which returns estimates for
successful fits only. See [the six-model example](docs/estimation.md#compare-distributions-on-one-history)
for two curves with similar fit quality and different local elasticities.

## Plot fitted curves

From a checkout, use `uv run --extra plot python`. Matplotlib is available
through the optional `plot` extra. Call `result.plot()` to inspect observations,
the isotonic steps, the fitted curve, elasticity, hazard and exposure together.
Use `comparison.plot()` to see how the choice of distribution affects elasticity.

```python
figure = result.plot()
figure.savefig("price-response.pdf")
comparison.plot().savefig("comparison.png", dpi=180)
```

The [plotting guide](docs/plotting.md) reproduces the six-model comparison
below and shows how to draw individual panels on your own Matplotlib axes.

![Survival and point elasticity for six fitted distributions](docs/images/distribution-comparison.png)

## Compare two prices with a known rate

A fully specified distribution works on its own. The rate below is
illustrative and measured per unit of price.

```pycon
>>> from survprice.distributions import Exponential
>>> model = Exponential(rate=0.01)
>>> model.elasticity(100)
-1.0
>>> round(float(model.demand_ratio(from_price=100, to_price=110)), 4)
0.9048

```

At the supplied rate, raising the price from 100 to 110 implies about 9.52%
less demand. Elasticity describes the local response at 100. The ratio
compares the two prices directly.

## Choose a curve

All six models expose `survival`, `log_survival`, `hazard`, `elasticity`,
and `demand_ratio`. Import them from `survprice.distributions`.

| Model | Assumption |
| --- | --- |
| `Uniform(upper)` | Demand falls linearly to zero at the upper price. |
| `Exponential(rate)` | Equal price increments reduce demand by the same fraction. |
| `Pareto(shape, minimum)` | Elasticity is constant above a minimum price. |
| `Logistic(location, scale)` | Demand drops fastest near a threshold price. |
| `Weibull(shape, scale)` | The magnitude of elasticity follows a power of price. |
| `LogLogistic(shape, scale)` | Elasticity approaches a finite lower bound. |

Two models can agree on elasticity at today's price and disagree on the
effect of a large change. Here both give −1 at 100. Doubling the price
retains about 37% of demand in one model and 50% in the other.

```pycon
>>> from survprice.distributions import Exponential, Pareto
>>> curves = [Exponential(rate=0.01), Pareto(shape=1, minimum=50)]
>>> [m.elasticity(100) for m in curves]
[-1.0, -1.0]
>>> [round(float(m.demand_ratio(100, 200)), 4) for m in curves]
[0.3679, 0.5]

```

## For AI agents

The installed package includes a guide with a tested JSON example, unit checks,
and what to do when inputs are missing. Scalar calls return plain Python
floats. Arrays follow NumPy broadcasting. Computation runs locally without
network access, prompts, or a plotting backend.

Read it offline from any Python session.

```pycon
>>> from importlib.resources import files
>>> guide = files("survprice").joinpath("agents.md").read_text(encoding="utf-8")
>>> guide.splitlines()[0]
'# Using SurvPrice from an AI agent'

```

The source archive includes the formulas and boundary conventions in
`docs/distributions.md`. MIT licensed.

## Author

Created and maintained by [Egor Tishchenko](https://github.com/tynegr).
