# SurvPrice — Price Elasticity in Python

Use survival analysis to estimate how demand, conversion, or other metrics
respond to price changes.

SurvPrice fits and compares six curves using a pandas DataFrame. Choose a
nonnegative metric you expect to stay flat or fall as price rises.

## Installation

With Python 3.11 or later, install the alpha release from PyPI.

```sh
python -m pip install "survprice==0.1.0a4"
```

For plots, install the same release with Matplotlib instead.

```sh
python -m pip install "survprice[plot]==0.1.0a4"
```

## What happens if the price rises from 110 to 120?

The fitted exponential model predicts **32.65% less demand** in this
synthetic example. Each row gives the total units sold while a product
was available at one price. Pass the number of days as exposure so the
model compares units sold per day.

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
fit = PriceSurvival().fit(sales, price="price", quantity="units", exposure="days")
change_pct = 100 * (fit.demand_ratio(110, 120) - 1)

round(fit.elasticity(110), 2), round(change_pct, 2)
```

```text
(-4.35, -32.65)
```

At 110, a 1% price increase corresponds to roughly 4.35% less demand.
For the full move to 120, use the demand ratio. Local elasticity can
change along the curve. Historical sales alone cannot establish causation.

**Upgrading from 0.1.0a3?** Both `PriceSurvival` and `compare_distributions`
now default to `binning="exact"`. Each price stays separate after rounding
to two decimals. Pass `binning="auto"` to keep the previous behavior, which
switches to quantiles at the ninth distinct price with `n_bins=8`.

## What if some prices have zero sales?

For integer sales counts, try `PriceSurvival(method="poisson")`. It uses
exposure and zero counts directly. Keep periods when the product was
available and nobody bought it. Exclude stockouts. The default method
remains log least squares with isotonic regression.

## Can I model conversion instead of sales per day?

Yes. Use the number of visits with a purchase as `quantity` and the total
number of eligible visits as `exposure`. Compare similar audiences and
count each visit once. A fall from 10% conversion to 8% is a 20% relative
decrease. The corresponding `demand_ratio` is 0.8.

## What does the model assume?

SurvPrice uses a survival function to describe the share of buyers willing
to pay at least a given price. With a constant audience, the ratio of two
survival values gives the fraction of demand retained after a price increase.

The default exponential model assumes that equal price increases remove
the same fraction of remaining demand. Use `compare_distributions` to
compare it with Pareto, Weibull, logistic, log-logistic and uniform curves.
Inspect `fit.curve` for the data behind the estimate and `fit.summary()`
for a JSON-ready report. The optional `survprice[plot]` extra enables
`fit.plot()`. Pass `reference_price=110` to see the estimated percentage
change in revenue relative to 110 at equal exposure.

For sales, `fit.revenue_change(110, 120)` gives the percentage change in
expected revenue at equal exposure. With repeated independent observations
at each price, use `fit.elasticity_interval(110, random_state=42)` for
numerical bounds without Matplotlib or
`fit.plot(confidence_level=0.95)` for pointwise bootstrap intervals.
Keep the original observations for this calculation. A single total per
price, as in the example above, lacks the variation needed for resampling.

The package includes an offline guide for AI agents in `survprice/agents.md`.
