---
title: Plot demand curves and price elasticity in Python
description: Visualize observed sales, fitted survival, elasticity and exposure in Matplotlib. Compare models on the same axes and export a figure.
---

# Plot demand curves and price elasticity in Python

Install the plotting extra with Python 3.11 or later.

```sh
python -m pip install "survprice[plot]==0.1.0a3"
```

From a checkout, run `uv sync --extra plot`.
Matplotlib is optional. Plotting uses the fitted results in memory and never
refits a distribution, changes the global style or calls `show()`.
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
assert len(figure.axes) == 4
```

![Logistic fit with survival, elasticity, hazard and exposure](images/price-response.png)

- **Relative survival** shows observed demand per exposure unit divided by
  its maximum, the weighted isotonic steps when enabled and the fitted curve
  normalized at the lowest bin mean. At prices 55 and 70 demand rises from
  80 to 86 units per day. The isotonic fit pools the two observations.
- **Point elasticity** is the local percentage response to a 1% price
  increase. The horizontal guide marks unit elasticity at −1.
- **Hazard** is the negative slope of log demand per price unit. An infinite
  hazard at zero is labeled separately from the finite values.
- **Exposure** shows the amount of evidence at each bin mean in the units
  supplied to the fit. Hatched bars mark bins excluded by `min_exposure`.

For [Poisson fits](methods.md), the overview reports deviance. The isotonic
steps are a visual diagnostic. Uniform survival can reach zero inside the
observed range, so the elasticity and hazard lines stop before the cutoff.

Fitted curves stay within the eligible price range. Excluded observations
remain visible in the survival and exposure panels. The Pareto threshold
uses the right-hand derivative described in the [model guide](distributions.md).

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

![Fitted survival and elasticity across six distributions](images/distribution-comparison.png)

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
