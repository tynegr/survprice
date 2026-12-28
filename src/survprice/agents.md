# Using SurvPrice from an AI agent

Use `survprice.distributions` to compare prices under a specified model.
This alpha cannot fit a curve to sales history or recommend an optimal price.

## Check the inputs

Ask for the model, its parameters and the price unit if any are missing.
Never substitute example values. Both prices must be finite and nonnegative.
All parameters must be finite and positive except `location`, which can be
any finite real number.

| Constructor | Boundary or interpretation |
| --- | --- |
| `Uniform(upper)` | At or above `upper`, demand is zero. Only the destination can be there for a ratio. |
| `Exponential(rate)` | Hazard is constant at `rate`. |
| `Pareto(shape, minimum)` | Elasticity is zero below `minimum` and `-shape` at or above it. |
| `Logistic(location, scale)` | Survival is 0.5 at `location` when it is a valid price. |
| `Weibull(shape, scale)` | At shape one, equivalent to `Exponential(rate=1/scale)`. |
| `LogLogistic(shape, scale)` | Survival is 0.5 at `scale`. Elasticity approaches `-shape`. |

When converting dollars to cents, multiply prices, `upper`, `minimum`,
`location`, and `scale` by 100. Divide `rate` by 100 and keep `shape` unchanged.

## Return a machine-readable result

For a change from 100 to 110 USD at a supplied rate of 0.01 per USD, keep the
inputs beside the result. The following example runs offline after installation.

```pycon
>>> import json
>>> from survprice.distributions import Exponential
>>> model = Exponential(rate=0.01)
>>> start, end = 100, 110
>>> ratio = float(model.demand_ratio(from_price=start, to_price=end))
>>> report = {
...     "model": "exponential",
...     "price_unit": "USD",
...     "rate_per_unit": model.rate,
...     "from_price": start,
...     "to_price": end,
...     "elasticity_at_start": model.elasticity(start),
...     "demand_ratio": round(ratio, 6),
...     "demand_change_pct": round(100 * (ratio - 1), 2),
... }
>>> json.dumps(report, allow_nan=False)
'{"model": "exponential", "price_unit": "USD", "rate_per_unit": 0.01, "from_price": 100, "to_price": 110, "elasticity_at_start": -1.0, "demand_ratio": 0.904837, "demand_change_pct": -9.52}'

```

This JSON is an example of a caller-defined report. For arrays, use
`.tolist()` before JSON encoding. Keep full precision until the reporting step.

## Interpret and handle errors

- Report a modeled decrease of 9.52% under the supplied rate. The calculation
  alone cannot establish causation or predict the absolute number of sales.
- Use `elasticity(price)` for a local percentage response and
  `demand_ratio(from_price, to_price)` for a finite price change.
- Check for infinities before encoding JSON. For `Uniform`, log survival is
  −∞ at and above the cutoff. For `Weibull` and `LogLogistic`, hazard at zero
  is +∞ when shape is below one. Report the boundary explicitly.
- On `ValueError`, check units, input domains, and array shapes. On
  `FloatingPointError`, report the numerical limit. Never replace a failed
  calculation with zero or a made-up rate.

Use `help(Exponential)` to inspect method signatures and return types offline.
