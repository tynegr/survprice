# Using SurvPrice from an AI agent

Use `PriceSurvival` for historical sales and `survprice.distributions`
for a known model. Neither route recommends an optimal price.

## Estimate parameters from a table

Confirm the price unit, unit of quantity, product, exposure convention
and model family. Use total sales per row. Explicit exposure is a positive
duration or count, such as days available. Alternatively pass `time="week"`
to count distinct periods in each price bin. With neither column, every
row has unit exposure. Confirm that assumption before using it.

The default `binning="exact"` keeps each price rounded to two decimals
separate. Use it for fixed prices and experiments. For dynamic prices,
`binning="auto"` uses quantiles above `n_bins` distinct rounded prices
(default 8). Quantiles depend on the input rows, so aggregating visits
can change the bins. To reproduce the 0.1.0a3 default, pass `binning="auto"`
to `PriceSurvival` or `compare_distributions`.

For conversion, confirm which visits were eligible and what counted as
success. Use visits with a purchase as quantity and all eligible visits
as exposure. Check that the counts are integers and that successes never
exceed visits. Passing a precomputed rate as quantity would divide by
visits twice. Report relative changes separately from percentage points.
For other rates, check that a nonincreasing response to price makes sense.

```python
import json

import pandas as pd

from survprice import PriceSurvival

data = pd.DataFrame({"p": [10, 20, 30], "q": [80, 60, 20], "days": [2, 3, 2]})
fit = PriceSurvival().fit(data, price="p", quantity="q", exposure="days")

record = fit.summary()
record["elasticity_at_20"] = round(fit.elasticity(20), 4)
json.loads(json.dumps(record, allow_nan=False))["elasticity_at_20"]
```

```text
-1.3863
```

The default model estimates an exponential rate. Pass, for example,
`distribution=Weibull(shape=1.5)` to hold shape fixed during training.
The Pareto minimum defaults to the lowest eligible price and must be
positive. Tell the reader which parameters were supplied. Inspect
`fit.curve` and report excluded bins, zero sales and any extrapolation.
The default `min_exposure=None` keeps every bin. A positive threshold
filters summed exposure after grouping. Only eligible bins determine
the normalization maximum. Use `min_exposure=2` for the 0.1.0a4 filter.
The default `method="log_ls"` uses exposure weights and a survival floor of
0.000001. Set `monotonic=False` to skip pooling before the log fit.

For integer sales counts, especially with zeros, consider `method="poisson"`
on either `PriceSurvival` or `compare_distributions`. Use the original totals
and the actual exposure. Omit `monotonic` or pass `False`. The isotonic
curve is diagnostic only. Keep zero counts for available periods and
exclude stockouts. The Poisson likelihood does not enforce a limit of
one purchase per visit. Use the log fit for continuous metrics.

Inspect `fit.summary()["warnings"]` even if Python warnings are muted.
Preserve each code, affected prices and message. A `zero_sales` warning
flags log fits with eligible zeros. An `isotonic_reversal` means the
overall weighted log trend declines only after pooling. With
`limited_price_data` the fit has no residual degrees of freedom. Report
`fixed_params`, `derived_params` and `estimated_params` separately. Use
`excluded_prices` and `zero_sales_prices` for the bin audit.
A later extrapolation warning belongs to that price query.

Report `diagnostics.method`. For Poisson report `log_likelihood`, `deviance`
and `aic` from the diagnostics. Compare AIC only within the same count
data, bins and exposures. For log fits report `fit_r2`. Preserve missing
metrics as JSON nulls. A step, flat or limiting curve can leave the
parameters unidentified. Return that reason without inventing a slope.

Fitted survival is relative to the lowest bin mean. Avoid interpreting it as
purchase probability. Report the price range and assumptions with
the estimate. An association in historical sales does not
establish causation. If the fit fails, describe the input or identification
problem. Never silently switch distributions or reduce the exposure threshold.

## Compare models on the same observations

Use `compare_distributions` to vary the distribution while holding binning,
exposure and smoothing fixed. With no `distributions` argument, it tries all
six families. Include each requested family in the report. Preserve failures
as messages and missing estimates as JSON nulls. The two prices below are
enough for the exponential rate. Estimating both Weibull parameters with a
free intercept requires at least three eligible price bins.

```python
import json

import pandas as pd

from survprice import compare_distributions
from survprice.distributions import Exponential, Weibull

data = pd.DataFrame({"p": [10, 20], "q": [80, 60], "days": [2, 3]})
comparison = compare_distributions(
    data,
    price="p",
    quantity="q",
    exposure="days",
    distributions=[Exponential(), Weibull()],
)
table = comparison.summary(price=20).reset_index()
rows = json.loads(table.to_json(orient="records"))

[(row["distribution"], row["elasticity"] is None, row["error"]) for row in rows]
```

```text
[('exponential', False, None),
 ('weibull', True, 'Need at least 3 eligible bins for this fit.')]
```

Use `comparison.results["exponential"]` for the individual fit and its
diagnostics. `comparison.elasticity(price)` returns a mapping for successful
families only. For equal price steps, a constant percentage loss suggests
`Exponential`. For equal percentage steps, it suggests `Pareto` above its
minimum. State which assumption each candidate makes.

Compare elasticities at the same price inside the shared range. For a
specific price move, check `demand_ratio` against comparable observations
held out of fitting. If the data cannot distinguish the models, report
the estimates side by side. Avoid selecting a winner from training R²
or assigning a confidence level to the spread between models.

## Report numerical uncertainty and revenue

Use `ci = fit.elasticity_interval(price, random_state=42)` for a 95%
pointwise interval with 1,000 draws by default. Check
`fit.summary()["bootstrap_available"]` and confirm independence first.
Report `ci.lower`, `ci.upper`, `ci.confidence_level`, `ci.random_state`,
`ci.successful` and `ci.attempts`. For arrays, encode unsupported NaN
bounds as JSON null with an explanation. The fit count can exceed the
number of draws supporting one price. See the resampling rules below.

For quantities sold, `fit.revenue_change(from_price, to_price)` returns
percent change at equal exposure. A value of −5 means a 5% decrease.
Use a positive starting price inside the fitted range with positive
demand. Confirm the price is per sold unit before interpreting conversion
counts as sales. These methods work without Matplotlib.

## Export a figure when requested

The optional `plot` extra provides Matplotlib. Use `fit.plot()` for a single
model or `comparison.plot()` for relative demand and elasticity across models.
Both return a figure. In a headless process set `MPLBACKEND=Agg` before
starting Python. Save with `figure.savefig(path, bbox_inches="tight")` and
close the figure with `matplotlib.pyplot.close(figure)`. No display is needed.
If Matplotlib is unavailable, the numerical results still work.

Use the numerical methods for reported values. Explain excluded bins and
report any failed distributions alongside the chart.

For a single fitted result, request `fit.plot(confidence_level=0.95, random_state=42)`
only with repeated independent observations at each eligible price. Request
`fit.plot_elasticity()` with the same options for a single panel. Set
`reference_price` on `fit.plot()` to show the percent change in expected
revenue at equal exposure in a fourth panel. Use `fit.plot_hazard()` separately. The baseline must be positive,
in range and have positive fitted demand.

Bootstrap resamples rows within prices, keeping quantity and exposure
together. With `time=`, each distinct period at a price is one unit. Never
expand a single aggregate into identical daily rows. Few periods, dependence
or a model chosen after seeing the results can make intervals misleading.
Report the seed, confidence level and successful fits out of `n_bootstrap`
(default 1000). Bands are pointwise under the chosen family. At least
90% of draws must support a point. Report failures instead of silently
switching models or inventing intervals.

## Check the inputs for a known model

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

```python
import json

from survprice.distributions import Exponential

model = Exponential(rate=0.01)
start, end = 100, 110
ratio = float(model.demand_ratio(from_price=start, to_price=end))
report = {
    "model": "exponential",
    "price_unit": "USD",
    "rate_per_unit": model.rate,
    "from_price": start,
    "to_price": end,
    "elasticity_at_start": model.elasticity(start),
    "demand_ratio": round(ratio, 6),
    "demand_change_pct": round(100 * (ratio - 1), 2),
}
json.dumps(report, allow_nan=False, indent=2)
```

```text
{
  "model": "exponential",
  "price_unit": "USD",
  "rate_per_unit": 0.01,
  "from_price": 100,
  "to_price": 110,
  "elasticity_at_start": -1.0,
  "demand_ratio": 0.904837,
  "demand_change_pct": -9.52
}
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
