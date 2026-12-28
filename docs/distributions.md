---
title: How to choose a demand curve for price elasticity
description: Compare six demand models in Python. See why Weibull and log-logistic curves with similar training scores predict different responses to a price increase.
---

# How to choose a demand curve

Start with the price you care about. For sensitivity around 100, compare
`elasticity(100)`. For a proposed move from 100 to 110, compare
`demand_ratio(100, 110)`. Two curves can give different answers to one
question even when they agree on the other.

## Which curve should I try first?

Look at **units sold per day available** (or per unit of your chosen
exposure) for the same product under comparable conditions. Start with
prices near the one you care about. A promotion or a stockout can make a
price look like a threshold.

| What you see in the data | Try this model | What to check |
| --- | --- | --- |
| Each $10 increase costs about 5 sales per day. | `Uniform()` | A straight line eventually hits zero. Is that cutoff plausible? |
| Each $10 increase costs about 5% of remaining demand. | `Exponential()` | Compare equal **amounts**, such as 100 → 110 and 110 → 120. |
| Each 10% price increase costs about 5% of remaining demand. | `Pareto()` | Compare equal **percentages**, such as 100 → 110 and 110 → 121, above the minimum price. |
| Sales change little at low prices, then drop sharply around one price. | `Logistic()` | Look for observations on both sides of the drop. |
| The percentage lost per $10 increase grows or shrinks steadily. | `Weibull()` | A shape above 1 means growing losses in percent. Below 1 they shrink. At 1 the model is exponential. |
| The percentage lost per 10% price increase grows, then levels off. | `LogLogistic()` | Check several high prices for a plateau in sensitivity. |

If one assumption fits your setting, choose a single model such as
`PriceSurvival(distribution=Logistic())` and [fit it to the history](estimation.md).
With no argument, `PriceSurvival()`
uses `Exponential()`. With only two eligible prices you can fit an
exponential rate for decreasing demand, but you have no third point to
check the shape.

If several assumptions seem plausible, pass those families to
`compare_distributions`. It holds the data, exposure weights and smoothing
fixed so you can see how much the choice matters. With the optional
plotting extra, [plot both curves](plotting.md#compare-distributions)
to see where their elasticities diverge.

## When two curves fit equally well

Suppose buyers become more price sensitive as prices rise. Will that
sensitivity eventually level off? Weibull lets the magnitude of elasticity
keep growing. LogLogistic puts a limit on it.

In the [seven-price example](estimation.md#compare-distributions-on-one-history),
the nearest prices on either side of 100 are 80 and 120. Both curves pass
close to the observed demand levels but bend differently between them.
By default, `fit_r2` measures how closely the model follows smoothed log
demand across all eligible prices, weighting each by exposure. Elasticity
depends on the slope of log demand against log price **at 100**.

Here are two fitted models and two ways to check them on synthetic data.

| Model | Training R² | Elasticity at 100 | Predicted demand change from 100 to 110 |
| --- | ---: | ---: | ---: |
| Weibull | 0.998 | −2.29 | −22.2% |
| LogLogistic | 0.999 | −2.81 | −27.1% |

### Which estimate should I use at 100?

Look for small price changes on both sides of 100. Suppose an independent
experiment found 51.4 sales per day at 99 and 48.6 at 101. Using the
midpoints of demand (50) and price (100), demand fell 5.6% as price rose
2%. The **arc elasticity** over this short interval is −5.6 / 2 = **−2.80**.

Compare that value with each model's `arc_elasticity(99, 101)`.
LogLogistic comes closer here (−2.81 versus −2.29). A short interval
approximates the local slope. The experiment cannot measure the exact
derivative at 100.

### What if I plan to raise the price to 110?

Check `demand_ratio(100, 110)` directly. Suppose another test recorded
500 sales in 10 days at 100 and 312 sales in 8 days at 110. Demand fell
from 50 to 39 units per day, a **22% drop**. Weibull missed by 0.2 percentage
points and LogLogistic by 5.1. **Weibull came closer for this larger move**
despite its lower training R².

### How to use the result

- **Before choosing**, repeat the relevant check on several comparable
  [observations held out of the fit](https://otexts.com/fpp3/toolbox.html#sec-accuracy).
  Prefer the model with consistently smaller errors for similar moves.
  Inspect `comparison.errors` and keep both prices inside each fit's
  `price_range`.
- **If you lack comparable tests or the errors are too close to call**,
  give both estimates with their assumptions. Here the two models put
  elasticity at 100 between −2.81
  and −2.29. This spread describes sensitivity to the model choice.
  It carries no statistical confidence level. Historical sales alone
  cannot establish a causal effect.

### Reproduce the comparison

Keep the test observations out of the fit, including binning and isotonic
regression. The report gives absolute errors in elasticity units for
99 → 101 (`arc_error`) and percentage points for 100 → 110 (`error_pp`).

```python
import pandas as pd

from survprice import compare_distributions
from survprice.distributions import LogLogistic, Weibull

history = pd.DataFrame(
    {
        "price": [40, 60, 80, 100, 120, 140, 160],
        "units": [190, 176, 146, 100, 54, 24, 10],
        "days": [2] * 7,
    }
)
comparison = compare_distributions(
    history,
    price="price",
    quantity="units",
    exposure="days",
    distributions=[Weibull(), LogLogistic()],
)

observed_arc = ((48.6 - 51.4) / 50) / ((101 - 99) / 100)
observed_ratio = (312 / 8) / (500 / 10)

report = {}
for name, fit in comparison.results.items():
    arc = fit.arc_elasticity(99, 101)
    ratio = fit.demand_ratio(100, 110)
    report[name] = {
        "fit_r2": round(fit.diagnostics.fit_r2, 3),
        "elasticity": round(fit.elasticity(100), 2),
        "arc_error": round(abs(arc - observed_arc), 2),
        "change_pct": round(100 * (ratio - 1), 1),
        "error_pp": round(100 * abs(ratio - observed_ratio), 1),
    }

report
```

```text
{'weibull': {'fit_r2': 0.998,
             'elasticity': -2.29,
             'arc_error': 0.51,
             'change_pct': -22.2,
             'error_pp': 0.2},
 'log_logistic': {'fit_r2': 0.999,
                  'elasticity': -2.81,
                  'arc_error': 0.01,
                  'change_pct': -27.1,
                  'error_pp': 5.1}}
```

## Compare scenarios

At price 100, both of these curves have elasticity −1. They make different
predictions when the price doubles.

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

Local sensitivity alone cannot select between these curves. Compare the
model assumptions with observed behavior over the price range of interest.

## Common definitions

For a fixed audience of size `A`, write expected demand as `Q(p) = A S(p)`,
where `S` is the survival function of willingness to pay. Differentiating
`log Q(p) = log A + log S(p)` eliminates the unknown audience size.

- `survival(p)` gives the probability of willingness to pay at least `p`.
- `log_survival(p)` gives its natural logarithm.
- `hazard(p) = −d log S(p) / dp` measures sensitivity per unit of price.
- `elasticity(p) = −p hazard(p)` measures local percentage sensitivity.
- `demand_ratio(p, q) = exp(log S(q) − log S(p))` compares two prices.

All prices are finite and nonnegative. Use the same price unit for
`minimum`, `upper`, `location`, and `scale`. The rate uses reciprocal price
units. The shape is dimensionless. All parameters must be finite and
strictly positive except `location`, which can be any finite real number.

## Linear demand · Uniform

`Uniform(upper=u)` assumes willingness to pay is uniform on [0, u].
Each unit increase removes the same absolute amount of demand up to u.

For p < u, `S(p) = 1 − p/u`. Differentiating `log(u − p) − log u`
gives `h(p) = 1/(u − p)` and `ε(p) = −p/(u − p)`.

At or above u, survival is zero and log survival is −∞. A move there from
below u gives a zero multiplier. Starting there gives a zero denominator.
The ratio from such a price, hazard, and elasticity there raise `ValueError`.

See [SciPy uniform](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.uniform.html).

## Constant hazard · Exponential

`Exponential(rate=r)` has `log S(p) = −r p`, so `h(p) = r` and `ε(p) = −r p`.
See [the exponential model](exponential.md) for a worked example.

## Constant elasticity above a threshold · Pareto

`Pareto(shape=k, minimum=m)` assumes everyone in the modeled audience will
pay at least m. Below m, survival is one, hazard and elasticity are zero.

For p ≥ m, `S(p) = (m/p)^k`. Differentiating `k (log m − log p)` gives
`h(p) = k/p` and `ε(p) = −k`. At m, these are right-hand values.
Set the minimum explicitly. It cannot be inferred from ratios above m.

See [SciPy Pareto](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.pareto.html).

## Price threshold · Logistic

`Logistic(location=m, scale=s)` places the midpoint at m. The standard
logistic distribution allows negative willingness to pay, so even at zero
price the probability can be below one. Only nonnegative prices are accepted.

Let `z = (p − m)/s`. Then `S(p) = 1/(1 + exp(z))`. The derivative of
`−log(1 + exp(z))` gives `h(p) = (1 − S(p))/s` and `ε(p) = −p h(p)`.

See [SciPy logistic](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.logistic.html).

## Power-shaped elasticity · Weibull

`Weibull(shape=k, scale=s)` has `S(s) = exp(−1)`. The hazard increases
for k > 1 and decreases for k < 1. At k = 1 this is the exponential model
with rate 1/s.

Let `x = p/s`. Differentiating `log S(p) = −x^k` gives
`h(p) = (k/s) x^(k−1)` and `ε(p) = −k x^k`.

See [SciPy Weibull minimum](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.weibull_min.html).

## Bounded elasticity · LogLogistic

`LogLogistic(shape=k, scale=s)` has a median of s. Its elasticity approaches
−k at high prices.

Let `x = p/s`. Then `S(p) = 1/(1 + x^k)`. Differentiating
`−log(1 + x^k)` gives `h(p) = (k/s) x^(k−1)/(1 + x^k)` and
`ε(p) = −k (1 − S(p))`.

See [SciPy Fisk](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.fisk.html).

## Boundaries and numerical limits

At price zero, all models return elasticity zero by the right-hand limit.
For Weibull and LogLogistic the hazard there is +∞ for k < 1, 1/s for
k = 1, and zero for k > 1. Check for nonfinite values before JSON encoding.

Use log survival or the ratio directly when small probabilities round to
zero. An overflow in a float64 calculation raises `FloatingPointError`.
Array operations use NumPy broadcasting. An invalid element rejects the
whole call.
