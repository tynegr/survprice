# SurvPrice

SurvPrice is a Python library for analysts and AI agents exploring how demand
changes with price. It uses survival functions to compute price elasticity
and compare two prices.

**Alpha scope.** Choose a distribution and supply its parameters. Fitting
models to sales history is planned for a later release.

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
