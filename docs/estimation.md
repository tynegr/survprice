---
title: Estimate price elasticity from historical sales
description: Fit a demand curve to sales in pandas. Normalize by days available, handle zero sales, smooth noisy data and check the fitted elasticity.
---

# Estimate price elasticity from historical sales

One row records the units sold at a price over an observation period.
Use a single product and comparable selling conditions. Include periods with
zero sales when the product was available. A stockout provides no information
about unmet demand. Promotions, changes in traffic and seasonal trends can
confound the association between price and sales.

If you count visits instead of days, see [price elasticity of conversion](conversion.md).
If you have many distinct prices, [choose how to group them](#how-should-i-group-prices).

`PriceSurvival()` starts with an exponential curve. Each equal price step
reduces demand by the same percentage under that assumption. If you expect
a different pattern, [choose a curve](distributions.md) or
[compare several](#compare-distributions-on-one-history).

This guide uses the default `method="log_ls"`. For sales counts, especially
when some prices had no purchases, see [choosing an estimation method](methods.md).
The Poisson fit uses the same grouping and exposure rules but fits the
counts directly. Its isotonic curve is for inspection only.

```python
import pandas as pd

from survprice import PriceSurvival

sales = pd.DataFrame(
    {
        "price": [100, 110, 120, 130],
        "units": [240, 100, 240, 60],
        "days": [3, 4, 6, 3],
    }
)

result = PriceSurvival().fit(sales, price="price", quantity="units", exposure="days")
demand = result.curve["demand"].tolist()
survival = result.curve["isotonic_survival"].round(3).tolist()

demand, survival
```

```text
([80.0, 25.0, 40.0, 20.0], [1.0, 0.425, 0.425, 0.25])
```

## Why use an isotonic curve?

Anyone willing to pay 120 would also pay 110. With the same audience and
a stable [distribution of willingness to pay](mathematics.md#what-sales-can-tell-us),
expected demand can stay flat or fall as price rises. Observed sales can
still rise, as they do here from 25 to 40 units per day.

The [three curves on the plot](plotting.md) show how that assumption
affects the estimate.

- **Empirical** shows observed sales per day relative to their maximum.
- **Isotonic** gives the closest nonincreasing sequence, weighting squared
  errors by exposure. It allows flat stretches and imposes no particular
  distribution. Here it pools the two middle prices at
  (100 + 240) / (4 + 6) = 34 units per day, or 34 / 80 = 0.425.
- **Fitted** uses one distribution across the price range. The exponential
  model [predicts a 32.65% drop](mathematics.md) from 110 to 120 because
  all four prices contribute to its rate.

The fitted model already enforces nonincreasing demand. The optional
isotonic step changes **the values the model fits**. By default
SurvPrice pools increases before taking logs. With `monotonic=False` it
fits the same model directly to the log of empirical relative demand.

### What if sales rise with price?

Suppose each price was available for three days. All values below are
units per day, so the four prices carry equal weight.

| Sales pattern | At 100 | At 110 | At 120 | At 130 |
| --- | ---: | ---: | ---: | ---: |
| Steady rise, observed | 20 | 30 | 40 | 50 |
| Steady rise, isotonic | 35 | 35 | 35 | 35 |
| Rise then drop, observed | 20 | 40 | 60 | 30 |
| Rise then drop, isotonic | 40 | 40 | 40 | 30 |

**Steady rise.** Pooling all four prices gives their mean of 35. A flat
curve provides no evidence of a decline. The default exponential fit
raises `ValueError`. Fitting the rising observations directly also fails.

**Rise then drop.** The first three prices pool at 40, leaving a drop to
30 at the last price. The exponential fit now gives an elasticity of
−0.95 at 110. Without pooling, the overall slope of log sales is positive,
so the model cannot estimate a decreasing curve.

```python
import pandas as pd

from survprice import PriceSurvival


def elasticity_at_110(daily_sales, monotonic):
    sales = pd.DataFrame(
        {
            "price": [100, 110, 120, 130],
            "units": [3 * daily for daily in daily_sales],
            "days": [3] * 4,
        }
    )
    model = PriceSurvival(monotonic=monotonic)
    try:
        result = model.fit(sales, price="price", quantity="units", exposure="days")
    except ValueError as error:
        return str(error)
    return round(result.elasticity(110), 2)


rise = [20, 30, 40, 50]
drop = [20, 40, 60, 30]
{
    "rise, pooled": elasticity_at_110(rise, monotonic=True),
    "rise, raw": elasticity_at_110(rise, monotonic=False),
    "drop, pooled": elasticity_at_110(drop, monotonic=True),
    "drop, raw": elasticity_at_110(drop, monotonic=False),
}
```

```text
{'rise, pooled': 'Flat demand after smoothing cannot identify a decreasing '
                 'curve.',
 'rise, raw': 'The observed slope does not identify a decreasing curve.',
 'drop, pooled': -0.95,
 'drop, raw': 'The observed slope does not identify a decreasing curve.'}
```

In the second example, the entire decline in the pooled data comes from
the last price. Before relying on −0.95 at 110, check whether traffic,
promotions or availability differed across prices. Pooling cannot separate
those effects from the effect of price.

## How should I group prices?

Use **`exact`** for a price list or a price experiment. If 100 and 110 are
two separate offers, you usually want to keep both. Use **`auto`** when
prices vary frequently and nearby prices are interchangeable for your
analysis. Grouping can help when each price has little exposure.

As of 0.1.0a4, both `PriceSurvival` and `compare_distributions` default to
`binning="exact"`. To reproduce the 0.1.0a3 default, pass `binning="auto"`.
Passing `n_bins` alone leaves the default mode in place.

| Mode | When to use it | How prices are grouped |
| --- | --- | --- |
| `exact` | Fixed prices, experiment arms or totals by price | One bin per distinct price rounded to two decimal places. `n_bins` does not limit the count. |
| `auto` | Dynamic prices with many small variations | Use exact groups through `n_bins` distinct rounded prices (default 8), then switch to quantiles. |
| `quantile` | You want roughly equal row counts per bin | Split the input rows by price quantiles. Ties can reduce the number of bins. |
| `uniform` | You want equal price intervals | Divide the price range into equal widths. Exposure can vary across intervals. |

### What changes at the ninth price?

Here each of nine prices has two days of exposure. With `exact`, 100 and
110 stay separate. With `auto` and the default `n_bins=8`, they share a bin
at 105. The fit then uses their combined sales over four days.

```python
import pandas as pd

from survprice import PriceSurvival

sales = pd.DataFrame(
    {
        "price": [100, 110, 120, 130, 140, 150, 160, 170, 180],
        "units": [90, 80, 70, 60, 50, 40, 30, 20, 10],
        "days": [2] * 9,
    }
)
columns = dict(price="price", quantity="units", exposure="days")
exact = PriceSurvival(binning="exact").fit(sales, **columns)
auto = PriceSurvival(binning="auto").fit(sales, **columns)

{
    "exact": exact.curve["price"].tolist(),
    "auto": auto.curve["price"].tolist(),
}
```

```text
{'exact': [100.0, 110.0, 120.0, 130.0, 140.0, 150.0, 160.0, 170.0, 180.0],
 'auto': [105.0, 120.0, 130.0, 140.0, 150.0, 160.0, 170.0, 180.0]}
```

**Check exposure before fitting.** By default, `min_exposure=None` keeps
every bin, even a single row or a fraction of a day. Supply the actual
days or visits when rows represent different levels of exposure. To
require a week per price, pass `exposure="days"` to `fit` and set
`PriceSurvival(min_exposure=7)`. Both estimators and comparisons accept
a positive threshold in the chosen exposure units. Use `min_exposure=2`
for the 0.1.0a4 filter. Check `fit.curve["is_valid"]` for eligibility.

**Check the level of aggregation.** Quantiles use
[input rows](https://pandas.pydata.org/docs/reference/api/pandas.qcut.html).
With one row per visit, a popular price has more weight in the bin
boundaries than it does with one row per price. If you switch between
those two representations, use `exact` and preserve the totals and
exposure at each price.

## From sales to a relative curve

1. Use finite nonnegative prices and quantities. A row represents one
   exposure unit by default. With `time="week"`, count distinct nonmissing
   period labels within each bin. With `exposure="days"`, sum positive
   finite durations instead. Use one exposure convention per fit.
2. [Group prices](#how-should-i-group-prices) before checking exposure.
   Represent each bin by the arithmetic mean of its observed prices.
3. For each bin divide total units by exposure w to obtain demand D.
   Divide D by the largest D among eligible bins. Bins below an explicit
   `min_exposure` remain in the table but do not enter estimation or set
   the normalization maximum. Their relative demand can exceed one.
4. For the default log fit, fit a nonincreasing sequence to the eligible empirical values by
   [weighted isotonic regression](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.isotonic_regression.html).
   The pool adjacent violators algorithm minimizes the sum of squared
   deviations weighted by w. With `monotonic=False` use the empirical
   values directly. Use a floor of 0.000001 before taking logs. This
   convention makes the tail sensitive to bins with zero sales.

## Estimation with a free intercept

Let y be the log of the resulting relative demand. For a candidate model
write f(p) = log S(p). Minimize

    sum_i w_i [y_i - a - f(p_i)]²

over the free parameters and intercept a. For each candidate the optimal
a is the weighted mean of y − f. Subtracting this mean removes the unknown
demand scale. Changing the unit of quantity leaves the estimate unchanged.

For the exponential model the rate is minus the weighted regression slope
of y on price. For Pareto the shape is minus the slope on
log(max(price, minimum) / minimum). Its minimum stays fixed, by default at
the lowest eligible bin price. Supply a positive minimum if that price is zero.
The other models use [SciPy least squares](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html)
on the centered residuals. The solution may be a local minimum.
All parameter domains follow the [distribution definitions](distributions.md).
For log least squares the uniform cutoff must exceed all eligible bin prices.

Omit a parameter to estimate it. Supply it to hold it fixed. A free
intercept requires at least one more eligible bin than free parameters,
with at least two bins overall. A flat isotonic curve cannot identify
a decreasing response. The fit raises an error when the data cannot
support the requested estimate.

A Weibull model with shape fixed at one should give the same response as
the exponential model. Its scale equals the reciprocal of the fitted rate.

```python
import math

import pandas as pd

from survprice import PriceSurvival
from survprice.distributions import Weibull

sales = pd.DataFrame(
    {
        "price": [100, 110, 120, 130],
        "units": [240, 100, 240, 60],
        "days": [3, 4, 6, 3],
    }
)

result = PriceSurvival().fit(sales, price="price", quantity="units", exposure="days")
fixed = PriceSurvival(distribution=Weibull(shape=1)).fit(
    sales, price="price", quantity="units", exposure="days"
)

math.isclose(fixed.params["scale"], 1 / result.params["rate"], rel_tol=1e-6)
```

```text
True
```

## Reading a result

`result.survival(p)` gives S(p) / S(p₀), with p₀ the lowest bin mean,
including excluded bins. This equals one at the reference price and can
exceed one below it. The absolute probability of buying is unknown.
The constant factor cancels from the hazard, elasticity and demand ratios.
For the chart use `curve["fitted_relative_demand"]`. It includes the fitted
scale and shares the denominator of `empirical_survival` (maximum eligible
observed demand). Values outside the eligible range are missing.
`fitted_survival` continues to match `result.survival(p)`.
`result.distribution` holds the fitted distribution in its original units.

`result.price_range` spans eligible bin means. Evaluating outside that
range triggers an extrapolation warning. Use `elasticity(p)` for a local
response and `demand_ratio(p, q)` for a finite price change. For two
distinct prices the midpoint arc elasticity divides the change in demand
relative to average demand by the change in price relative to average price.

For log least squares, `result.diagnostics.fit_r2` uses weighted log residuals and the fitted
intercept. It measures agreement with the smoothing target. It can be
negative for a poor fit and says nothing about causal effects. Monotonicity
is one minus the share of total absolute empirical change due to increases.
Sign consistency is the share of adjacent eligible pairs with falling demand.
Use `result.summary()` for a JSON-compatible record and `result.curve`
to inspect individual bins. An empty isotonic column means smoothing was
disabled. Excluded bins have no isotonic estimate.

## When should I check the estimate?

Each successful fit can issue Python warnings. They leave the selected
method and its results unchanged. Inspect `fit.summary()["warnings"]` for
the same fit-time messages, stable codes and affected bin prices, even
with Python warnings filtered. The classes are available from `survprice`.

| Warning and code | Trigger | What to check |
| --- | --- | --- |
| `ZeroSalesWarning` · `zero_sales` | An eligible bin has zero sales in a log fit. | Inspect the pooled target and the log floor. Consider Poisson for integer counts. |
| `IsotonicWarning` · `isotonic_reversal` | The exposure-weighted slope of log demand against price is nonnegative before pooling and negative after it. | Check comparable conditions and the raw data. This trend diagnostic applies across families. |
| `LimitedPriceDataWarning` · `limited_price_data` | Eligible bins equal free distribution parameters plus one fitted demand scale. | There are no residual degrees of freedom. Check the shape with additional prices. |

Both trends use the same log floor. If x is price and y is log demand,
the slope has the sign of Σ wᵢ (xᵢ − x̄)(yᵢ − ȳ), with exposure weights.
Only log fits with pooling can trigger this diagnostic. Comparisons issue
each distinct warning once and retain each model's own warnings.
`ExtrapolationWarning` applies to a later price query and stays separate.

The report includes the method, binning, threshold, smoothing, input column
names, fixed and estimated parameters, excluded prices and prices with
zero sales. An omitted Pareto minimum comes from the eligible range and
appears in `derived_params`. A fixed parameter stays fixed in every
bootstrap draw, even when its value matches a fitted estimate.

## Get numerical intervals and revenue changes

With independent daily observations, request a pointwise percentile
interval at one price or an array of prices. This reuses the same
[bootstrap calculation](mathematics.md#pointwise-bootstrap-intervals)
as the plots. Both numerical methods work without Matplotlib.

```python
import numpy as np
import pandas as pd

from survprice import PriceSurvival

rng = np.random.default_rng(42)
sales = pd.DataFrame(
    {
        "price": np.tile([300, 400, 500, 600, 700], 30),
        "units": rng.poisson([22, 15, 10, 7, 4], size=(30, 5)).ravel(),
    }
)
fit = PriceSurvival().fit(sales, price="price", quantity="units")
ci = fit.elasticity_interval(500, confidence_level=0.95, random_state=42)
{
    "elasticity": round(fit.elasticity(500), 2),
    "interval": (round(ci.lower, 2), round(ci.upper, 2)),
    "successful": ci.successful,
    "attempts": ci.attempts,
    "revenue_change_pct": round(fit.revenue_change(500, 550), 2),
}
```

```text
{'elasticity': -1.92,
 'interval': (-2.15, -1.72),
 'successful': 1000,
 'attempts': 1000,
 'revenue_change_pct': -9.25}
```

The model estimates 9.25% less revenue at 550 for equal exposure. The
interval describes elasticity at 500. Use a positive starting price with
positive demand inside the fitted range. The destination can be an array.
Revenue here assumes a unit price per item sold.

Each eligible price needs at least two independent rows or periods.
An aggregate for 30 days cannot supply the day-to-day variation. Use
`n_bootstrap` to change the default 1,000 draws. Fix `random_state` to
reproduce them. The last set of draws is shared with plots at the same
count and seed. `successful` counts fitted models. Some draws can have
undefined elasticity near a Uniform cutoff. Where fewer than 90% of all
draws support a price, the bounds are NaN. If no price meets this rule,
the call raises `ValueError`.

## Compare distributions on one history

Fit several families to the same observations to check how much the
elasticity estimate depends on the assumed shape. For example, these
synthetic totals cover two days at each of seven prices.

```python
import pandas as pd

from survprice import compare_distributions

history = pd.DataFrame(
    {
        "price": [40, 60, 80, 100, 120, 140, 160],
        "units": [190, 176, 146, 100, 54, 24, 10],
        "days": [2] * 7,
    }
)

comparison = compare_distributions(history, price="price", quantity="units", exposure="days")
table = comparison.summary(price=100)
columns = ["fit_r2", "elasticity"]
selected = table.loc[["weibull", "log_logistic"], columns]

{
    "families": table.index.tolist(),
    "price_range": comparison.results["weibull"].price_range,
    "estimates": selected.round(3).to_dict(orient="index"),
}
```

```text
{'families': ['uniform',
              'exponential',
              'pareto',
              'logistic',
              'weibull',
              'log_logistic'],
 'price_range': (40.0, 160.0),
 'estimates': {'weibull': {'fit_r2': 0.998, 'elasticity': -2.29},
               'log_logistic': {'fit_r2': 0.999, 'elasticity': -2.809}}}
```

At 100 both curves fit the historical log demand closely. Their elasticities
differ by about 0.52 because the two families imply different local slopes.
[Check both models on separate price tests](distributions.md#when-two-curves-fit-equally-well)
for a small change around 100 and a larger move to 110. A higher training
R² alone cannot tell you which model will be closer.

`compare_distributions` accepts the same column names as `PriceSurvival.fit`
and the same `method`, `binning`, `n_bins`, `min_exposure` and `monotonic` options as
the estimator. It constructs one set of bins, eligibility flags, exposures
and targets. Each family estimates its own demand scale and free
parameters with the selected method. The summary keeps the requested
order and reports each model's parameters and fitting errors. The
`n_free_params` column counts
estimated distribution parameters only. It excludes the intercept, fixed
values and the Pareto minimum.

Pass a nonempty sequence of distribution instances to limit the comparison.
Each family can appear once. Access individual fits through `results` and
evaluate several prices at once with `elasticity`. Here we check that the
two equivalent models agree at all three prices.

```python
import numpy as np
import pandas as pd

from survprice import compare_distributions
from survprice.distributions import Exponential, Weibull

history = pd.DataFrame(
    {
        "price": [40, 60, 80, 100, 120, 140, 160],
        "units": [190, 176, 146, 100, 54, 24, 10],
        "days": [2] * 7,
    }
)

pair = compare_distributions(
    history,
    price="price",
    quantity="units",
    exposure="days",
    distributions=[Exponential(), Weibull(shape=1)],
)
estimates = pair.elasticity([80, 100, 120])
np.allclose(estimates["exponential"], estimates["weibull"], rtol=1e-6, atol=0)
```

```text
True
```

A failed fit remains in the summary with its reason in `error`. The
`errors` mapping contains those reasons by family. Only successful fits
appear in `results` and `elasticity`. Invalid shared inputs or a comparison
with no successful fit raise an exception. Price evaluation follows the
same domain and extrapolation rules as a single fit. For example, requesting
elasticity at or above a fitted uniform cutoff raises `ValueError`.
Use `summary()` without a price to inspect the fits independently of a
particular scenario.
