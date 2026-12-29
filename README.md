# SurvPrice — Price Elasticity in Python

Use survival analysis to estimate how demand, conversion, or other metrics
respond to price changes.

SurvPrice fits and compares six curves using a pandas DataFrame. Choose a
nonnegative metric you expect to stay flat or fall as price rises.

[Documentation](https://tynegr.github.io/survprice/) · [Fit a curve](docs/estimation.md) · [Choose a model](docs/distributions.md) · [Plot results](docs/plotting.md) · [Guide for AI agents](src/survprice/agents.md)

## Quick start

With Python 3.11 or later, install the alpha release from PyPI.

```sh
python -m pip install "survprice==0.1.0a4"
```

For plots, install the same release with Matplotlib instead.

```sh
python -m pip install "survprice[plot]==0.1.0a4"
```

Each Python example runs in a fresh notebook cell.

**Upgrading from 0.1.0a3?** Prices now stay separate by default after
rounding to two decimals. Pass `binning="auto"` to keep the previous
grouping behavior. See the [release notes](CHANGELOG.md).

### Estimate price elasticity from historical sales

What would happen to demand if you raised the price from **110 to 120**?
The default exponential model predicts a **32.65% drop** in this example.
Each row below gives total sales and the number of days the product was
available at that price. Pass `exposure="days"` to compare sales per day.

```python
import pandas as pd

from survprice import PriceSurvival

data = pd.DataFrame(
    {
        "price": [100, 110, 120, 130],
        "sales": [240, 100, 240, 60],
        "days": [3, 4, 6, 3],
    }
)

result = PriceSurvival().fit(data, price="price", quantity="sales", exposure="days")

{
    "elasticity": round(result.elasticity(110), 2),
    "demand_ratio": round(result.demand_ratio(110, 120), 4),
}
```

```text
{'elasticity': -4.35, 'demand_ratio': 0.6735}
```

- **At 110**, the elasticity of −4.35 means a 1% price increase corresponds
  to roughly 4.35% less demand.
- **From 110 to 120**, the demand ratio of 0.6735 means the model predicts
  67.35% of the original demand, a **32.65% drop**.

This example uses synthetic data. Historical sales alone cannot establish
the causal effect of a price change.

By default, every price bin enters the fit. Use `min_exposure=2` for the
0.1.0a4 filter or choose a threshold in your own exposure units.

For fixed price lists and experiments, keep the default `binning="exact"`.
For frequent small price changes, consider
`binning="auto"`. See [how to group prices](docs/estimation.md#how-should-i-group-prices).

### What if some prices have zero sales?

Keep periods when the product was available and nobody bought it. For
integer sales counts, try `PriceSurvival(method="poisson")`.
It uses the actual counts and exposure, including zeros. See the
[pizza example and method guide](docs/methods.md) before choosing a fit.
The default remains log least squares with isotonic regression.

### Can I estimate the price elasticity of conversion?

Yes. Pass the count of visits with a purchase as `quantity` and all eligible
visits as `exposure`. In the [conversion example](docs/conversion.md),
traffic doubles and more visitors buy, yet conversion falls from 10% to 8%.
That is a **20% relative decrease**, or 2 percentage points.

## Plot the fitted curve

Call `result.plot()` to see how the model fits the same four prices.

![Exponential fit to daily sales at four prices, with elasticity and days available](docs/images/quickstart.png)

The observed sales rate rises from 25 to 40 units per day between 110 and
120. Under the model, anyone willing to pay 120 would also pay 110.
To keep demand from rising with price, [isotonic regression](docs/estimation.md#why-use-an-isotonic-curve)
pools those observations at 34 per day (orange).
The exponential curve (green) uses all four prices to estimate the decline.
Observed and fitted demand share the same scale. The lower panel shows
exposure. Use `result.plot_hazard()` for a separate hazard chart.
The [step-by-step derivation](docs/mathematics.md) explains why the model
predicts a drop even though both prices have the same smoothed demand.

Inspect `result.curve` for the values behind the chart and `result.summary()`
for a JSON-ready report. Check `result.summary()["warnings"]` for
[fit warnings](docs/estimation.md#when-should-i-check-the-estimate)
about zero sales, a trend that reverses after pooling or too few prices
to assess fit.

Have independent daily observations at each price?
Use `result.elasticity_interval(110, random_state=42)` for numerical
bounds. For sales, `result.revenue_change(110, 120)` gives the estimated
percent change at equal exposure. [See the numerical example](docs/estimation.md#get-numerical-intervals-and-revenue-changes).

`result.plot(confidence_level=0.95)` adds a pointwise bootstrap band for
elasticity. Pass `reference_price` to see the change in expected revenue
relative to that price. The [pizza example](docs/plotting.md#bootstrap-confidence-intervals)
uses the original daily rows. The aggregated totals above lack that detail.

<details>
<summary>Run the full plotting example in a notebook</summary>

```python
# Requires survprice[plot]
import pandas as pd

from survprice import PriceSurvival

data = pd.DataFrame(
    {
        "price": [100, 110, 120, 130],
        "sales": [240, 100, 240, 60],
        "days": [3, 4, 6, 3],
    }
)

result = PriceSurvival().fit(data, price="price", quantity="sales", exposure="days")
figure = result.plot()
assert len(figure.axes) == 3
```

Use `figure.savefig("response.png", dpi=144)` to export the chart.
The [plotting guide](docs/plotting.md) explains each panel.

</details>

## Choose a curve

The default `PriceSurvival()` fits an exponential curve. Each equal price
increase removes the same fraction of remaining demand. If you expect
a different pattern, pass a model from `survprice.distributions`.

| Model | When to try it |
| --- | --- |
| `Uniform(upper)` | Equal price steps cost the same number of sales until demand reaches zero. |
| `Exponential(rate)` | Equal price steps cost the same percentage of sales. |
| `Pareto(shape, minimum)` | Equal percentage price increases cost the same percentage of sales above a minimum price. |
| `Logistic(location, scale)` | Most of the drop in sales happens around a threshold price. |
| `Weibull(shape, scale)` | The percentage lost per equal price step steadily rises or falls. |
| `LogLogistic(shape, scale)` | The percentage lost per 10% price increase grows and then levels off. |

Omit a parameter to estimate it or supply a value to hold it fixed.
For example, `PriceSurvival(distribution=Weibull(shape=1.5))` estimates
only the scale. The [selection guide](docs/distributions.md) explains
how to check each assumption.

<details>
<summary>What if two curves both look plausible?</summary>

Use `compare_distributions` to see how much the estimate at 110 depends on
the model. This example compares equal price steps with equal percentage
steps on the same sales history.

```python
import pandas as pd

from survprice import compare_distributions
from survprice.distributions import Exponential, Pareto

data = pd.DataFrame(
    {
        "price": [100, 110, 120, 130],
        "sales": [240, 100, 240, 60],
        "days": [3, 4, 6, 3],
    }
)

comparison = compare_distributions(
    data,
    price="price",
    quantity="sales",
    exposure="days",
    distributions=[Exponential(), Pareto()],
)
comparison.summary(price=110)["elasticity"].round(2).to_dict()
```

```text
{'exponential': -4.35, 'pareto': -4.54}
```

Inspect `comparison.errors` for failed fits. If the choice affects your
decision, [check both predictions on a separate price test](docs/distributions.md#when-two-curves-fit-equally-well).

</details>

## Use a known rate without sales data

A fully specified distribution works on its own. The rate below is
illustrative and measured per unit of price.

```python
from survprice.distributions import Exponential

model = Exponential(rate=0.01)
elasticity = model.elasticity(100)
ratio = model.demand_ratio(from_price=100, to_price=110)

elasticity, round(ratio, 4)
```

```text
(-1.0, 0.9048)
```

At the supplied rate, raising the price from 100 to 110 implies about 9.52%
less demand. Elasticity describes the local response at 100. The ratio
compares the two prices directly.

## For AI agents

The installed package includes a guide with a tested JSON example, unit checks,
and what to do when inputs are missing. Scalar calls return plain Python
floats. Arrays follow NumPy broadcasting. Computation runs locally without
network access, prompts, or a plotting backend.

Read it offline from any Python session.

```python
from importlib.resources import files

guide = files("survprice").joinpath("agents.md").read_text(encoding="utf-8")
guide.splitlines()[0]
```

```text
# Using SurvPrice from an AI agent
```

The source archive includes the formulas and boundary conventions in
`docs/distributions.md`. MIT licensed.

## Author

Created and maintained by [Egor Tishchenko](https://github.com/tynegr).
