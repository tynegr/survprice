# SurvPrice

SurvPrice is a Python library for analysts and AI agents exploring how demand
changes with price. It uses survival functions to compute price elasticity
and compare two prices.

**Alpha scope.** Supply the rate of an exponential model. Estimating a rate
from sales history is planned for a later release.

## Compare two prices

From a checkout, run `uv run python` and try this example. The rate is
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

## For AI agents

Use the [agent guide](docs/agents.md) for a tested JSON example, unit checks,
and what to do when inputs are missing. Scalar calls return plain Python
floats. Arrays follow NumPy broadcasting. Computation runs locally without
network access, prompts, or a plotting backend.

See the [model assumptions](docs/exponential.md) and
[contributor guide](CONTRIBUTING.md). MIT licensed.
