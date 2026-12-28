# SurvPrice

SurvPrice is a Python library for analysts and AI agents exploring how demand
changes with price. It uses survival functions to compute price elasticity
and compare two prices.

**Alpha scope.** Supply the rate of an exponential model. Estimating a rate
from sales history is planned for a later release.

## Compare two prices

Run this example in Python (`uv run python` from a checkout). The rate is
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

The source archive includes `docs/exponential.md` and
`CONTRIBUTING.md`. MIT licensed.

## Author

Created and maintained by [Egor Tishchenko](https://github.com/tynegr).
