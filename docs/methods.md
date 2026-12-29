---
title: Choosing an estimation method
description: Choose log least squares or Poisson maximum likelihood for price elasticity. See how exposure, zero counts and parameter limits affect the estimate.
---

# Choosing an estimation method

The **distribution** determines how expected demand changes with price.
The **method** determines how to estimate that curve from observations.
Both return the same price-response methods. Poisson estimation is available
starting in 0.1.0a4.

| Data and goal | Start with | What happens to zeros |
| --- | --- | --- |
| Relative demand, continuous quantities or conversion rates | `method="log_ls"` (default) | Floors the relative target at 0.000001 before taking logs |
| Counts of units sold over known exposure | `method="poisson"` | Uses zero counts directly in the likelihood |

For **log least squares**, `monotonic=True` pools local increases with
[isotonic regression](estimation.md#why-use-an-isotonic-curve).
Set it to `False` to fit the empirical log target directly.

For **Poisson**, give each row's nonnegative integer count and the time
the product was available. Keep a day with zero purchases if the product
was on offer. Exclude stockouts. The estimated mean falls with price even
when observed counts fluctuate. The orange isotonic curve on the plot is
a diagnostic only. Omit `monotonic` or set it to `False`. Asking to fit
smoothed counts with `monotonic=True` raises `ValueError`.

Use one row per period, `time`, or explicit `exposure` as described in
[fitting sales history](estimation.md). Repeated prices can be combined
by summing counts and exposure. For [bootstrap intervals](plotting.md#bootstrap-confidence-intervals),
keep the independent observations within each price. Grouping different prices approximates
their responses by the response at the bin mean. Use `binning="exact"`
for a fixed price list. Both methods keep all bins by default. Set a positive
`min_exposure` to exclude bins with less exposure.
When visits have a binary outcome, see [conversion rates](conversion.md).
A Poisson count has no upper bound at the number of visits.

## One pizza, five prices

Each price ran for five days. At the two middle prices, daily sales rose
from 12 to 14. The log fit pools them at 13. At 700 there were no sales.
The log of its replacement value has a large effect on the fitted slope.

```python
import pandas as pd

from survprice import PriceSurvival

sales = pd.DataFrame(
    {
        "price": [300, 400, 500, 600, 700],
        "sold": [100, 60, 70, 20, 0],
        "days": [5, 5, 5, 5, 5],
    }
)


def response(method):
    fit = PriceSurvival(method=method).fit(
        sales, price="price", quantity="sold", exposure="days"
    )
    return round(fit.elasticity(500), 2), round(fit.demand_ratio(500, 550), 3)


response("log_ls"), response("poisson")
```

```text
((-14.4, 0.237), (-2.69, 0.764))
```

These pairs give point elasticity at 500 and the fraction of demand
retained at 550. The exponential Poisson model predicts a drop of about
24%. That estimate still depends on the exponential assumption.

## Compare count models

```python
import pandas as pd

from survprice import compare_distributions

sales = pd.DataFrame(
    {
        "price": [300, 400, 500, 600, 700],
        "sold": [100, 60, 70, 20, 0],
        "days": [5, 5, 5, 5, 5],
    }
)
comparison = compare_distributions(
    sales, price="price", quantity="sold", exposure="days", method="poisson"
)
table = comparison.summary(price=500)
round(float(table.loc["weibull", "deviance"]), 2), sorted(comparison.errors)
```

```text
(9.68, ['log_logistic', 'logistic'])
```

Both sigmoid families approach a step near 600. Their steepness has no
stable finite estimate. Inspect `comparison.errors` before using the rows
that succeeded. Uniform can reach zero demand at 700. Its elasticity
there is undefined, so the Poisson comparison summary leaves it empty
and reports the reason. Call `elasticity` and `hazard` below the cutoff.

## Reading the diagnostics

- `log_ls` reports weighted `fit_r2` against its log target.
- `poisson` reports `log_likelihood` for the grouped counts, including
  the factorial terms. Deviance is twice the difference between the
  saturated log likelihood (one fitted mean per bin) and that of the fit.
  AIC equals 2k − 2ℓ, where k counts free distribution parameters **plus
  one** for the estimated demand scale. Fixed parameters do not count.
- Compare AIC only across Poisson fits to identical observations with the
  same binning and exposure. Smaller values favor the model under this
  criterion. R² and AIC have different scales and objectives. To compare
  methods, check predictions on the same held-out prices. Diagnostics
  that do not apply are `None` in the fitted result.

## What changed in a simulation?

In a synthetic experiment, each of six known demand families generated
2,000 independent histories per scenario. Counts were Poisson, with five
days each at 300, 400, 500, 600 and 700. The table shows mean absolute
error in elasticity at 500 when its true value was −2 and the expected
count there was five. The same family was fitted to its own data. Each
row includes only histories where all three fits gave finite estimates.

| Family | Raw log fit | Isotonic log fit | Poisson | Shared histories |
| --- | ---: | ---: | ---: | ---: |
| Exponential | 2.147 | 1.954 | 0.589 | 1,994 |
| Pareto | 1.602 | 1.426 | 0.500 | 1,997 |
| Uniform | 0.379 | 0.345 | 0.526 | 1,996 |
| Weibull | 0.864 | 0.805 | 0.813 | 1,231 |
| Logistic | 1.093 | 0.943 | 0.958 | 1,123 |
| LogLogistic | 1.219 | 0.920 | 0.928 | 1,273 |

For Exponential and Pareto, avoiding the log floor mattered most on
histories with zero sales. With Uniform, a run of zeros can put the fitted
cutoff too low. For the two-parameter families, check how often a finite
estimate is possible before interpreting a small error difference.
These simulations assume independent counts, a correctly specified family
and comparable selling conditions. Real demand may vary for other reasons.

Run `python scripts/compare_estimators.py` from the source checkout to
repeat this experiment. Numerical libraries can disagree on borderline
fits. In particular, when Weibull approaches a power law, its scale may
fall outside the numerical range. The estimator reports this explicitly.

## How the count fit works

Let each eligible price bin have a nonnegative price pᵢ, a positive exposure
tᵢ and an integer count yᵢ. Assume independent Poisson counts with mean
μᵢ = tᵢ A S(pᵢ). Here A is a positive rate per exposure unit, and S is one
of the [six demand curves](distributions.md). At least one sale is required.

    ℓ(A, θ) = Σᵢ [yᵢ log μᵢ − μᵢ − log(yᵢ!)]
    ∂ℓ/∂A = Σᵢ yᵢ / A − Σᵢ tᵢ S(pᵢ)
    Â = Σᵢ yᵢ / Σᵢ tᵢ S(pᵢ)

Substitute Â and discard terms independent of the shape parameters θ.
This leaves the task of maximizing Σᵢ yᵢ log qᵢ, where
qᵢ = tᵢ S(pᵢ) / Σⱼ tⱼ S(pⱼ). A zero contributes no log term but its
exposure still affects the denominator. A positive count requires positive
fitted demand. The fitting target never uses isotonic values or a survival floor.

- **Exponential and Pareto.** The log shape is linear in price or the log
  of price above a positive minimum. The score equates the observed and fitted
  mean of that predictor. Its derivative is proportional to minus the fitted
  variance. A finite, strictly positive slope magnitude is required.
- **Uniform.** A positive upper price U must exceed the highest price with
  sales. On the prefix below U let c be the exposure-weighted mean price.
  Then qᵢ is proportional to tᵢ [1 − (pᵢ − c)/(U − c)] with constant
  normalizer Σ tᵢ. The log likelihood is concave in 1/(U − c) within each
  prefix. Check the endpoints too. Hazard and elasticity are undefined at
  and above U, where survival is zero.
- **Weibull, Logistic and LogLogistic.** Shapes and scales are positive.
  The Logistic location may be any finite price. With both parameters free,
  write x for price (Logistic) or log price (the other two), rescaled from
  zero at the first price to one at the last price with sales. For b > 0 set
  H = (exp(b x) − 1)/(exp(b) − 1). The relative Weibull curve is exp(−a H)
  with a > 0. Both sigmoid curves are 1/[1 + (exp(a) − 1) H] with b > a > 0.
  These follow by dividing survival by its value at the first price.
  When the first price is zero and the predictor is logarithmic, use
  H = (p / p_last_sale)^b with b > 0. With one free parameter optimize
  directly along the remaining family.

A boundary can be a constant, an increasingly steep step, or a limiting
exponential or power law. Such a limit can describe the data well without
identifying finite parameters of the requested family. The fit reports the
problem instead of switching families. A numerical optimizer can also fail
to converge. Inspect the error and the observations before choosing a simpler
model.
