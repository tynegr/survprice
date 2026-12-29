---
title: Derive price elasticity from a survival function
description: Follow four prices from daily sales through weighted isotonic regression and a log fit to point elasticity and a predicted change in demand.
---

# From sales to price elasticity

In the [sales example](estimation.md), smoothing gives **34 units per day**
at both 110 and 120. Why does the fitted model predict a **32.65% drop**
between those prices?

The smoothing step can leave a flat stretch in the data. The exponential
model has just one rate for the entire price range. To see where that rate
comes from, follow the four prices through both steps.

## What sales can tell us

Let W be a buyer's willingness to pay and p a finite, nonnegative price.
Assume each potential buyer purchases one unit if W ≥ p. With a constant
audience of A > 0 potential buyers per day and a stable distribution of W,
expected daily demand is

    Q(p) = A S(p),    where S(p) = Pr(W ≥ p).

For any starting price p with positive demand, the audience size cancels
from the multiplier for a move to q.

    R(p, q) = Q(q) / Q(p) = S(q) / S(p)

This explains why relative demand is useful even when we do not observe
the number of potential buyers. If traffic varies with price, the observed
ratio also includes the factor A(q) / A(p). Dividing sales by days available
alone cannot remove that effect.

## Step 1. Pool increases in daily demand

For each price bin i, divide total units by exposure wᵢ to get daily
demand Dᵢ. Divide Dᵢ by the largest D among **eligible** bins to get
empirical relative demand eᵢ. Here the maximum is 80. The default keeps
all bins. An optional positive `min_exposure` filters bins after grouping.
An excluded point can exceed one on this scale. Its value has no effect
on the log floor or fitted slope. At least one eligible D must be positive.

| Price | Units | Days | Units/day | Empirical survival | Isotonic survival |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 240 | 3 | 80 | 1 | 1 |
| 110 | 100 | 4 | 25 | 0.3125 | 0.425 |
| 120 | 240 | 6 | 40 | 0.5 | 0.425 |
| 130 | 60 | 3 | 20 | 0.25 | 0.25 |

Order the eligible bins by increasing price. Weighted isotonic regression
chooses the closest nonincreasing sequence z on the original relative scale.

    Minimize  Σᵢ wᵢ (eᵢ − zᵢ)²    subject to z₁ ≥ z₂ ≥ … ≥ zₙ.

The two middle bins violate the constraint. Setting their values equal
and differentiating their combined squared error gives the weighted mean.

    z₂ = z₃ = (4 × 0.3125 + 6 × 0.5) / (4 + 6) = 0.425

That is 0.425 × 80 = 34 units per day. The longer observation contributes
more weight. The resulting sequence satisfies every constraint.

With `monotonic=False`, take zᵢ = eᵢ directly. In either case the target
for the next step is yᵢ = ln(max(zᵢ, 10⁻⁶)). The floor keeps zero sales
finite on the log scale. A zero-sales bin can still have a large influence
on the fitted slope.

## Step 2. Fit one curve to all eligible prices

For a candidate distribution with parameters θ and positive survival at
every eligible price, write fᵢ = ln S(pᵢ | θ). Allow a
free intercept a to account for the unknown demand scale. The weighted
sum of squared log errors is

    L(a, θ) = Σᵢ wᵢ (yᵢ − a − fᵢ)².

Define M(x) = Σᵢ wᵢ xᵢ / Σᵢ wᵢ. Setting the derivative with respect to a
to zero gives

    0 = −2 Σᵢ wᵢ (yᵢ − a − fᵢ)
    a = M(y) − M(f).

Substituting this value leaves only the centered differences. Adding
the same constant to every log target changes the intercept and leaves
the fitted shape unchanged.

    L(θ) = Σᵢ wᵢ [(yᵢ − M(y)) − (fᵢ − M(f))]²

### Solve for the exponential rate

For the [exponential model](exponential.md), fᵢ = −r pᵢ with r > 0.
Write Pᵢ = pᵢ − M(p) and Yᵢ = yᵢ − M(y). Differentiate the centered
loss with respect to r.

    L(r)  = Σᵢ wᵢ (Yᵢ + r Pᵢ)²
    L′(r) = 2 Σᵢ wᵢ Pᵢ (Yᵢ + r Pᵢ)
    r     = −Σᵢ wᵢ Pᵢ Yᵢ / Σᵢ wᵢ Pᵢ²

Here M(p) = 115.625 and M(y) ≈ −0.79472. The two sums give
r ≈ 62.99269 / 1593.75 ≈ **0.039525 per price unit**. The denominator
is positive for distinct prices. A nonnegative regression slope would
give r ≤ 0, so SurvPrice rejects that estimate.

For Pareto with fixed minimum m > 0, replace pᵢ in the regression by
ln(max(pᵢ, m) / m). The same formula gives the shape. If all prices
are at or below m, the denominator vanishes. For the other
[families](distributions.md#common-definitions), SurvPrice minimizes
the centered loss numerically over the free parameters.

### Check the fit

The reported `fit_r2` compares the minimized loss with the error of
predicting the weighted mean log target at every price.

    R² = 1 − L(θ) / Σᵢ wᵢ Yᵢ²

Here R² ≈ 0.835. A constant target gives a zero denominator and the fit
fails. To reproduce the score, include the fitted intercept. The
`fitted_survival` column uses a different normalization for reporting.
It divides S(p) by S(p₀), where p₀ is the lowest bin mean, even if that
bin was excluded. In this example p₀ = 100.

### Put observations and predictions on the same axis

Use M = max Dᵢ over eligible bins. Let b be the lowest eligible price
and r(p) = S(p)/S(b). The relative demand line is C r(p). The log fit
has ln C = Σ wᵢ [yᵢ − ln r(pᵢ)] / Σ wᵢ by the intercept equation.
For Poisson counts nᵢ with mean wᵢ M C r(pᵢ), setting the score for
ln C to zero gives C = Σ nᵢ / (M Σ wᵢ r(pᵢ)). Both compare fitted
demand with Dᵢ/M. A fitted level may exceed one. The line stops at the
eligible price limits, including when a cheaper price was excluded.
The constant C cancels in demand ratios and log derivatives.

## Step 3. Interpret the price change

Where demand is positive and differentiable and p > 0, the hazard h
measures the rate of decline in log demand per price unit. Point
elasticity ε measures the local percentage response.

    h(p) = −d ln S(p) / dp
    ε(p) = d ln Q(p) / d ln p = p Q′(p) / Q(p) = −p h(p)

For exponential demand, h(p) = r. At 110, ε(110) ≈ **−4.35**. Multiplying
this by the fractional price change 10 / 110 gives a first-order estimate
of a 39.52% drop. For the full move, use the exact multiplier.

    R(110, 120) = exp(−r × 10) ≈ 0.6735

That leaves **67.35% of demand**. The drop follows from the slope across
all four bins, even though the middle two have equal smoothed values.

For a single elasticity over the interval, `result.arc_elasticity(p, q)`
divides each change by its own midpoint before taking the ratio. Substitute
Q(q) = R Q(p) for distinct prices with positive starting demand.

    ε_arc = [(Q(q) − Q(p)) / (Q(q) + Q(p))] / [(q − p) / (q + p)]
          = [(R − 1) / (R + 1)] × [(q + p) / (q − p)]

This gives **−4.49** in either direction. As q approaches p at a smooth
positive price with positive demand, the midpoint formula converges to
the point elasticity.

## Reproduce the calculation

Compute the slope directly from the pooled daily sales, then check it
against the fitted model using the original totals.

```python
import math

import numpy as np
import pandas as pd

from survprice import PriceSurvival

sales = pd.DataFrame(
    {"price": [100, 110, 120, 130], "units": [240, 100, 240, 60], "days": [3, 4, 6, 3]}
)
p = sales["price"].to_numpy()
w = sales["days"].to_numpy()
y = np.log(np.array([80, 34, 34, 20]) / 80)
P = p - np.average(p, weights=w)
Y = y - np.average(y, weights=w)
rate = -np.sum(w * P * Y) / np.sum(w * P**2)
r2 = 1 - np.sum(w * (Y + rate * P) ** 2) / np.sum(w * Y**2)

fit = PriceSurvival().fit(sales, price="price", quantity="units", exposure="days")
assert math.isclose(fit.params["rate"], rate)
assert math.isclose(fit.diagnostics.fit_r2, r2)
ratio = math.exp(-rate * 10)
assert math.isclose(fit.demand_ratio(110, 120), ratio)
arc = (ratio - 1) / (ratio + 1) * (120 + 110) / (120 - 110)
assert math.isclose(fit.arc_elasticity(110, 120), arc)

{
    "rate": round(fit.params["rate"], 6),
    "point_at_110": round(fit.elasticity(110), 2),
    "change_pct": round(100 * (ratio - 1), 2),
    "arc_110_to_120": round(fit.arc_elasticity(110, 120), 2),
}
```

```text
{'rate': 0.039525,
 'point_at_110': -4.35,
 'change_pct': -32.65,
 'arc_110_to_120': -4.49}
```

## Pointwise bootstrap intervals

The [plotting guide](plotting.md#bootstrap-confidence-intervals) uses a
fixed price design. Within each eligible price, the n observations must be
independent, comparable units with n ≥ 2. A unit is a row of quantity and
positive exposure, or the total quantity in one distinct period for
`time=`, with exposure one. Draw n units with replacement independently
at each price. Keep each quantity paired with its exposure.

Keep the original bin prices and eligibility fixed. Recompute the sampled
totals and exposure weights. For log fits, repeat normalization, any
isotonic pooling and the log floor. Only resampled eligible bins
contribute to the normalization maximum. For Poisson fits, re-estimate
the model from the sampled counts and exposures. In both cases only the
originally free parameters vary.

At price p, evaluate point elasticity for each fitted curve. For revenue
per unit of exposure, divide p Q(p) by its value at a positive reference
price b with Q(b) > 0. The percent change in each draw is

    100 × [(p / b) R(b, p) − 1].

For `fit.revenue_change(b, p)`, b is a positive scalar in the eligible price
range with positive fitted demand. The destination p is nonnegative. At
zero price or zero destination demand the change is −100%. The expression
assumes a comparable quantity sold per exposure unit. Conversion counts
only represent units when every conversion buys one unit.

Both prices use the same draw. In particular, the change at b is always
zero. For confidence level 0 < c < 1 let a = (1 − c) / 2. Take the a and
1 − a quantiles of finite values separately at each price, using linear
interpolation. Require at least 90% of all attempted draws at each point.
This is a stability check, not a coverage guarantee. The interval describes
one price under the chosen family. It does not cover the whole curve jointly
or predict the next day's sales.
