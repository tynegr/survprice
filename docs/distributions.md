# Choosing a demand curve

Choose a model by the price response you expect. Keep the potential audience
fixed when interpreting survival as relative demand. The parameters below
describe a scenario supplied by the caller. To estimate unknown parameters,
see [Fitting a curve to sales](estimation.md). Sales history alone does not
establish the causal effect of a price change.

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
