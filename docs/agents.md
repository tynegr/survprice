# Using SurvPrice from an AI agent

Use `survprice.distributions.Exponential` when you have a known rate and need
to compare two prices. The alpha evaluates a model supplied by the caller.
It cannot estimate the rate from sales history or recommend an optimal price.

## Check the inputs

Require a positive finite rate, two finite nonnegative prices, and a common
price unit. A rate per dollar must be divided by 100 for prices in cents.
If the rate or units are missing, ask for them. Never substitute example values.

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
- On `ValueError`, check units, input domains, and array shapes. On
  `FloatingPointError`, report the numerical limit. Never replace a failed
  calculation with zero or a made-up rate.

See the [model definition](exponential.md) for all five methods and tail behavior.
