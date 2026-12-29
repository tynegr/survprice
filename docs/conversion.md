---
title: Price elasticity of conversion rate in Python
description: Estimate how purchase conversion changes with price from visit counts in pandas. Distinguish relative changes from percentage points when traffic varies.
---

# How does price affect conversion rate?

Use the number of visits with a purchase as `quantity` and the total
number of eligible visits as `exposure`. SurvPrice then fits conversions
per visit. Price elasticity measures the **relative** change in that rate
for a small relative change in price.

## What if more people buy at the higher price?

In this synthetic example, the number of purchases rises from 100 to 160
when the price rises from 100 to 110. Traffic doubles, so the share of
visits that convert actually falls.

| Price | Eligible visits | Visits with a purchase | Conversion rate |
| ---: | ---: | ---: | ---: |
| 100 | 1,000 | 100 | 10% |
| 110 | 2,000 | 160 | 8% |
| 120 | 1,500 | 96 | 6.4% |

Each equal price step retains 80% of the previous rate, which matches
the [exponential model](exponential.md).

```python
import pandas as pd

from survprice import PriceSurvival

traffic = pd.DataFrame(
    {
        "price": [100, 110, 120],
        "visits": [1000, 2000, 1500],
        "converted": [100, 160, 96],
    }
)
assert traffic["visits"].gt(0).all()
assert traffic["converted"].between(0, traffic["visits"]).all()
fit = PriceSurvival().fit(traffic, price="price", quantity="converted", exposure="visits")

{
    "observed_rates": fit.curve["demand"].round(3).tolist(),
    "elasticity_at_100": round(fit.elasticity(100), 2),
    "conversion_ratio": round(fit.demand_ratio(100, 110), 2),
}
```

```text
{'observed_rates': [0.1, 0.08, 0.064],
 'elasticity_at_100': -2.23,
 'conversion_ratio': 0.8}
```

At 100, a 1% price increase corresponds to roughly **2.23% lower conversion**
in relative terms. For the full move to 110, multiply the 10% baseline by
0.8 to get 8%. That is a **20% relative decrease** and a drop of
**2 percentage points**. The fitted survival values are relative to a
reference price. Read the observed rates from `fit.curve["demand"]`.

## Which other metrics can I use?

The same approach can describe a nonnegative rate that plausibly stays
flat or falls as price rises. For example, count trial users who upgrade
per eligible trial user, or renewals per subscription up for renewal.
Revenue per visit can rise as price rises, so a decreasing curve may be
inappropriate for that metric.

- Use totals. SurvPrice divides the sum of events by the sum of exposures
  in each price bin. Passing rates as counts would divide by visits twice.
- For a price experiment, use [exact price bins](estimation.md#how-should-i-group-prices)
  to keep the tested prices separate. Quantile boundaries can change
  when you aggregate visits into one row per price.
- For conversion, count each eligible visit once and at most one success
  per visit. Keep the eligibility rule and conversion window fixed.
- Check audience mix, acquisition channels and availability. Adjusting
  for visit counts alone cannot establish that price caused the change.
- The [fit](estimation.md#estimation-with-a-free-intercept) uses weighted
  log rates. For [bootstrap intervals](plotting.md#bootstrap-confidence-intervals),
  keep independent rows within each price with conversions and visits paired.
  The bands describe the fitted response under resampling. They do not model
  a binomial probability. Check predictions against separate data.
