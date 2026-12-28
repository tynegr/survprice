# Fitting a curve to sales

One row records the units sold at a price over an observation period.
Use a single product and comparable selling conditions. Include periods with
zero sales when the product was available. A stockout provides no information
about unmet demand. Promotions, changes in traffic and seasonal trends can
confound the association between price and sales.

```pycon
>>> import pandas as pd
>>> from survprice import PriceSurvival
>>> sales = pd.DataFrame(
...     {
...         "price": [100, 110, 120, 130],
...         "units": [240, 100, 240, 60],
...         "days": [3, 4, 6, 3],
...     }
... )
>>> result = PriceSurvival().fit(sales, price="price", quantity="units", exposure="days")
>>> result.curve["demand"].tolist()
[80.0, 25.0, 40.0, 20.0]
>>> result.curve["isotonic_survival"].round(3).tolist()
[1.0, 0.425, 0.425, 0.25]

```

The two middle prices violate the decreasing order. Their pooled demand
is (100 + 240) / (4 + 6) = 34 per day. Relative to the maximum of 80 per
day, both now have survival 0.425.

## From sales to a relative curve

1. Use finite nonnegative prices and quantities. A row represents one
   exposure unit by default. With `time="week"`, count distinct nonmissing
   period labels within each bin. With `exposure="days"`, sum positive
   finite durations instead. Use one exposure convention per fit.
2. Group prices by cents (two decimal places) for `binning="exact"`.
   `"quantile"` uses [pandas.qcut](https://pandas.pydata.org/docs/reference/api/pandas.qcut.html)
   on rows and drops duplicate edges. Ties can reduce the bin count.
   `"uniform"` uses intervals of equal width. The default `"auto"` uses
   exact groups for at most `n_bins` distinct rounded prices and quantiles
   otherwise. The default target is eight bins. Represent a bin by the
   arithmetic mean of its observed prices.
3. For each bin divide total units by exposure w to obtain demand D.
   Empirical survival is D / max(D) across all bins. Keep bins below
   `min_exposure` (default 2) in the table but exclude them from estimation.
4. Fit a nonincreasing sequence to the eligible empirical values by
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
The uniform cutoff must exceed all eligible bin prices.

Omit a parameter to estimate it. Supply it to hold it fixed. A free
intercept requires at least one more eligible bin than free parameters,
with at least two bins overall. A flat isotonic curve cannot identify
a decreasing response. The fit raises an error when the data cannot
support the requested estimate.

```pycon
>>> from survprice.distributions import Weibull
>>> fixed = PriceSurvival(distribution=Weibull(shape=1)).fit(
...     sales, price="price", quantity="units", exposure="days"
... )
>>> import math
>>> math.isclose(fixed.params["scale"], 1 / result.params["rate"], rel_tol=1e-6)
True

```

## Reading a result

`result.survival(p)` gives S(p) / S(p₀), with p₀ the lowest bin mean,
including excluded bins. This equals one at the reference price and can
exceed one below it. The absolute probability of buying is unknown.
The constant factor cancels from the hazard, elasticity and demand ratios.
`result.distribution` holds the fitted distribution in its original units.

`result.price_range` spans eligible bin means. Evaluating outside that
range triggers an extrapolation warning. Use `elasticity(p)` for a local
response and `demand_ratio(p, q)` for a finite price change. For two
distinct prices the midpoint arc elasticity divides the change in demand
relative to average demand by the change in price relative to average price.

`result.diagnostics.fit_r2` uses weighted log residuals and the fitted
intercept. It measures agreement with the smoothing target. It can be
negative for a poor fit and says nothing about causal effects. Monotonicity
is one minus the share of total absolute empirical change due to increases.
Sign consistency is the share of adjacent eligible pairs with falling demand.
Use `result.summary()` for a JSON-compatible record and `result.curve`
to inspect individual bins. An empty isotonic column means smoothing was
disabled. Excluded bins have no isotonic estimate.
