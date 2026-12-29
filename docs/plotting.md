---
title: Plot demand curves and price elasticity in Python
description: Visualize observed sales, fitted relative demand, elasticity and exposure in Matplotlib. Compare models on the same axes and export a figure.
---

# Plot demand curves and price elasticity in Python

Install the plotting extra with Python 3.11 or later.

```sh
python -m pip install "survprice[plot]==0.1.0a5"
```

From a checkout, run `uv sync --extra plot`. In 0.1.0a5, the default
overview has three panels. A revenue baseline adds a fourth panel.
Matplotlib is optional. Plotting uses the fitted results in memory and only
refits when you request confidence intervals. It leaves the global style
alone and never calls `show()`.
Each block runs in its own notebook cell. In a script, call
`matplotlib.pyplot.show()` to display the figures.

## One distribution

These synthetic observations give total sales during periods of different
lengths. We keep all nine price levels and fit a logistic response.

```python
import pandas as pd

from survprice import PriceSurvival
from survprice.distributions import Logistic

sales = pd.DataFrame(
    {
        "price": [40, 55, 70, 85, 100, 115, 130, 145, 160],
        "days": [4, 8, 6, 9, 7, 5, 8, 6, 3],
        "units": [376, 640, 516, 621, 385, 215, 264, 144, 54],
    }
)
columns = dict(price="price", quantity="units", exposure="days")

fit = PriceSurvival(distribution=Logistic(), binning="exact").fit(sales, **columns)
figure = fit.plot()
assert len(figure.axes) == 3
```

![Logistic fit with relative demand, elasticity and exposure](images/price-response.png)

- **Relative demand** compares observed and fitted rates divided by the same
  maximum observed rate among eligible bins. The fitted line includes the
  estimated demand scale. Find its values in
  `fit.curve["fitted_relative_demand"]`. At prices 55 and 70 demand rises from
  80 to 86 units per day. The isotonic fit pools the two observations.
- **Point elasticity** is the local percentage response to a 1% price
  increase. The horizontal guide marks unit elasticity at −1.
- **Exposure** shows the amount of evidence at each bin mean in the units
  supplied to the fit. Hatched bars mark bins excluded by `min_exposure`.

For hazard per price unit, use the separate `fit.plot_hazard()` panel.
An infinite hazard at zero is labeled separately.

For [Poisson fits](methods.md), the overview reports deviance. The isotonic
steps are a visual diagnostic. Uniform survival can reach zero inside the
observed range, so the elasticity and hazard lines stop before the cutoff.

Fitted curves stay within the eligible price range. Excluded observations
remain visible in the demand and exposure panels. The Pareto threshold
uses the right-hand derivative described in the [model guide](distributions.md).

## Bootstrap confidence intervals

With repeated observations at each price, call
`fit.plot(confidence_level=0.95)` for a shaded band around point elasticity.
For just that panel, use `fit.plot_elasticity(confidence_level=0.95)`.
Leave out `confidence_level` to skip all resampling. Use
[`fit.elasticity_interval()` and `fit.revenue_change()`](estimation.md#get-numerical-intervals-and-revenue-changes)
for numerical results without Matplotlib.

Here a pizzeria tested five prices for 30 days each. The baseline pizza
costs 500. Pass `reference_price=500` to add a fourth panel showing the estimated
percentage change in revenue at equal exposure. This works with or without
intervals. Choose a positive price inside the fitted range where demand
is positive.

```python
import numpy as np
import pandas as pd

from survprice import PriceSurvival

rng = np.random.default_rng(42)
prices = np.array([300, 400, 500, 600, 700])
daily_sales = rng.poisson([22, 15, 10, 7, 4], size=(30, 5))
sales = pd.DataFrame({"price": np.tile(prices, 30), "units": daily_sales.ravel()})

fit = PriceSurvival().fit(sales, price="price", quantity="units")
figure = fit.plot(confidence_level=0.95, reference_price=500, random_state=42)
assert len(figure.axes) == 4
assert figure.axes[1].collections and figure.axes[2].collections
```

![Bootstrap intervals for pizza price elasticity and the change in revenue relative to 500](images/bootstrap.png)

The band estimates uncertainty at **one price at a time** under the chosen
curve. The revenue band meets zero at 500 because each fitted curve is
compared with itself. For another price, a band spanning zero means the
data are compatible with either a gain or a loss. It does not predict
tomorrow's sales or account for uncertainty about the choice of distribution.

### What data do I need?

- Supply independent, comparable observations. Without `time=`, each row
  is a unit. With `exposure=`, the exposure travels with the quantity.
  With `time=`, rows in the same period at one price form one unit.
- Use at least two units at every eligible price. A single total for 30 days
  contains no daily variation. Bins pooling multiple prices rounded to two
  decimals are unsupported. Use `binning="exact"` for a fixed price test.
- With few days or nearly identical observations, a band can be too narrow
  or have zero width. Serial dependence, promotions or changes in traffic
  mix can also make it misleading.

### What gets recalculated?

For each of 1,000 draws, SurvPrice samples with replacement separately at
each eligible price, recomputes quantities and exposures, and refits the
original family. Log least squares repeats isotonic pooling if enabled.
Poisson uses the sampled counts, including zeros. Fixed parameters stay
fixed. The legend reports successful fits. Fewer than 90% successful draws
raise `ValueError`. Where fewer than 90% support a particular price the
band stops, for example near a Uniform cutoff.

To keep plotting optional, a fitted result with suitable data retains
the quantity and exposure pairs needed for resampling. The first call
can take seconds for nonlinear models. Set `n_bootstrap` to change the
draw count and `random_state` to a nonnegative integer for reproducibility.
The result caches the last set of refits for that count and seed, even
when the seed is omitted. Changing the confidence level or reference price
reuses them. See the [percentile calculation](mathematics.md#pointwise-bootstrap-intervals).

## Compare distributions

```python
import pandas as pd

from survprice import compare_distributions

sales = pd.DataFrame(
    {
        "price": [40, 55, 70, 85, 100, 115, 130, 145, 160],
        "days": [4, 8, 6, 9, 7, 5, 8, 6, 3],
        "units": [376, 640, 516, 621, 385, 215, 264, 144, 54],
    }
)
columns = dict(price="price", quantity="units", exposure="days")

comparison = compare_distributions(sales, binning="exact", **columns)
pair = comparison.plot()
assert len(pair.axes) == 2
```

![Fitted relative demand and elasticity across six distributions](images/distribution-comparison.png)

Each family keeps the same color and line pattern in both panels. Compare
the local slopes near the price you care about. Curves with similar survival
can imply different responses to a small price change. If any family could
not be fitted, the figure reports the count. Read `comparison.errors` for
the reasons.

## Use your own axes and export

`plot()` returns a Matplotlib figure. Single-panel methods return an axes
object. Omit `ax` to create one or pass an existing axis for composition.

```python
from io import BytesIO

import matplotlib.pyplot as plt
import pandas as pd

from survprice import compare_distributions

sales = pd.DataFrame(
    {
        "price": [40, 55, 70, 85, 100, 115, 130, 145, 160],
        "days": [4, 8, 6, 9, 7, 5, 8, 6, 3],
        "units": [376, 640, 516, 621, 385, 215, 264, 144, 54],
    }
)
columns = dict(price="price", quantity="units", exposure="days")

comparison = compare_distributions(sales, binning="exact", **columns)
fit = comparison.results["logistic"]

custom, (left, right) = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
exposure = fit.plot_exposure(ax=left)
elasticity = comparison.plot_elasticity(ax=right)
assert exposure is left and elasticity is right

for axis in (left, right):
    axis.set_xlabel("Price (USD)")

pdf = BytesIO()
custom.savefig(pdf, format="pdf", bbox_inches="tight")
assert pdf.getvalue().startswith(b"%PDF")
```

A single fit offers `plot_survival()`, `plot_elasticity()`, `plot_hazard()`
and `plot_exposure()`. Comparisons offer `plot_survival()` and
`plot_elasticity()`. For a vector figure use `figure.savefig("response.svg")`
or `figure.savefig("response.pdf")`. For slides use
`figure.savefig("response.png", dpi=180)`.
