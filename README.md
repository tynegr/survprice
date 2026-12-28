# SurvPrice

SurvPrice is a Python library for analysts and AI agents exploring how demand
changes with price. It uses survival functions to compute price elasticity
and compare two prices.

## Estimate elasticity from historical sales

Paste any Python block into a fresh notebook cell with SurvPrice installed.
The output appears below the code. Each row in this example records units
sold and the number of days the price was available.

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
    "isotonic_survival": result.curve["isotonic_survival"].round(3).tolist(),
}
```

```text
{'elasticity': -4.35,
 'demand_ratio': 0.6735,
 'isotonic_survival': [1.0, 0.425, 0.425, 0.25]}
```

At 110 the estimated local elasticity is −4.35. A move from 110 to 120
leaves about 67.35% of demand under this fitted exponential model.
The [step-by-step derivation](docs/mathematics.md) explains why the model
predicts a drop even though both prices have the same smoothed demand.
These synthetic observations illustrate the method. Historical price
differences alone cannot establish a causal effect.

Use `time="week"` to count distinct periods per price bin, or omit both
time and exposure when rows cover equal periods. By default a bin needs
two exposure units. Inspect `result.curve` to see which bins qualified,
`result.params` for the estimates and `result.summary()` for a JSON-ready
report.

The default `PriceSurvival()` assumes that each $10 price increase removes
the same fraction of remaining demand. See [Choose a curve](#choose-a-curve)
for other patterns. Omit a parameter to estimate it,
or supply a value to hold it fixed. For example,
`PriceSurvival(distribution=Weibull(shape=1.5))` estimates only the scale.
See the [estimation guide](docs/estimation.md) for grouping, weighted
isotonic regression, the log-scale fit and model limitations.

## Compare distribution assumptions

Does demand fall by a similar percentage each time the price rises by
$10 (`Exponential`) or by 10% (`Pareto`)? If either seems plausible,
use `compare_distributions` to see how much that choice changes elasticity
at the same price. It prepares the data once and fits all six families
unless you specify a subset.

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
table = comparison.summary(price=110)
elasticities = table["elasticity"].round(2).to_dict()
price_range = comparison.results["pareto"].price_range

elasticities, price_range
```

```text
({'exponential': -4.35, 'pareto': -4.54}, (100.0, 130.0))
```

At 110 the estimated elasticity changes from −4.35 to −4.54 depending on
the assumption. Check `comparison.errors` for failed fits. If the estimates
differ enough to affect your decision, check predictions on comparable
price changes outside the training data. The [worked example](docs/distributions.md#when-two-curves-fit-equally-well)
shows why the closer estimate for a small change around 100 can miss the
effect of a move to 110, even with a higher training R².

## Plot fitted curves

From a checkout, use `uv run --extra plot python`. Matplotlib is available
through the optional `plot` extra. Call `result.plot()` to inspect observations,
the isotonic steps, the fitted curve, elasticity, hazard and exposure together.
Use `comparison.plot()` to see how the choice of distribution affects elasticity.

```python
# Requires survprice[plot]
import pandas as pd

from survprice import compare_distributions

data = pd.DataFrame(
    {
        "price": [40, 55, 70, 85, 100, 115, 130, 145, 160],
        "days": [4, 8, 6, 9, 7, 5, 8, 6, 3],
        "units": [376, 640, 516, 621, 385, 215, 264, 144, 54],
    }
)

comparison = compare_distributions(
    data, price="price", quantity="units", exposure="days", binning="exact"
)
figure = comparison.plot()
assert len(figure.axes) == 2
```

Use `figure.savefig("comparison.png", dpi=180)` to export the chart. The
[plotting guide](docs/plotting.md) also covers PDF export and drawing
individual panels on existing Matplotlib axes.

![Survival and point elasticity for six fitted distributions](docs/images/distribution-comparison.png)

## Compare two prices with a known rate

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

## Choose a curve

Start with units sold per day available under comparable conditions.
Import the models from `survprice.distributions`. The [selection guide](docs/distributions.md)
shows what to check for each pattern and how to handle a tie.

| Model | When to try it |
| --- | --- |
| `Uniform(upper)` | Equal price steps cost the same number of sales until demand reaches zero. |
| `Exponential(rate)` | Equal price steps cost the same percentage of sales. |
| `Pareto(shape, minimum)` | Equal percentage price increases cost the same percentage of sales above a minimum price. |
| `Logistic(location, scale)` | Most of the drop in sales happens around a threshold price. |
| `Weibull(shape, scale)` | The percentage lost per equal price step steadily rises or falls. |
| `LogLogistic(shape, scale)` | The percentage lost per 10% price increase grows and then levels off. |

All six models expose `survival`, `log_survival`, `hazard`, `elasticity`,
and `demand_ratio`.

Two models can agree on elasticity at today's price and disagree on the
effect of a large change. Here both give −1 at 100. Doubling the price
retains about 37% of demand in one model and 50% in the other.

```python
from survprice.distributions import Exponential, Pareto

models = [Exponential(rate=0.01), Pareto(shape=1, minimum=50)]
elasticities = [model.elasticity(100) for model in models]
ratios = [round(model.demand_ratio(100, 200), 4) for model in models]

elasticities, ratios
```

```text
([-1.0, -1.0], [0.3679, 0.5])
```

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
