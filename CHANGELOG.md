# Changelog

## 0.1.0a4 — 2026-12-29

### Upgrading from 0.1.0a3

`PriceSurvival` and `compare_distributions` now default to `binning="exact"`.
Each price rounded to two decimals gets its own bin, even above `n_bins`.
This can change elasticity estimates or leave too few bins meeting
`min_exposure`. Pass `binning="auto"` to keep the 0.1.0a3 behavior.

### Estimation and plots

- Add optional pointwise bootstrap intervals to `plot()` and `plot_elasticity()`
  for repeated observations at each price. Both fit methods reuse the same
  resampling procedure. Pass `reference_price` to `plot()` to replace hazard
  with percent change in expected revenue. Plain plots skip bootstrap refits.

- Fit sales counts with `method="poisson"` in `PriceSurvival` and
  `compare_distributions` for all six families. The likelihood uses exposure
  and observed zeros directly. Diagnostics include log likelihood, deviance
  and AIC. The default remains `log_ls` with isotonic regression.

## 0.1.0a3 — 2026-12-29

This alpha adds estimation from historical data. Pass sales and days
available to model daily demand, or converted visits and eligible visits
to model conversion. The known-rate exponential model from 0.1.0a1 still
works without historical data.

### Estimation and model comparison

- Fit six distributions with `PriceSurvival.fit`. Omit parameters to
  estimate them or supply values to hold them fixed.
- Use Uniform, Pareto, Logistic, Weibull and LogLogistic with the same
  scalar and array methods as Exponential.
- Compare distributions on the same sales history with `compare_distributions`.
  Inspect each fit, compare point elasticities at one or more prices, and
  see which families could not be estimated and why.
- Group prices into bins, normalize by exposure, smooth with weighted
  isotonic regression and fit on a log scale with a free intercept.
- Inspect per-bin curves, diagnostics, relative survival, point and midpoint
  arc elasticity, and extrapolation warnings.

### Installation, plotting and examples

- Fitting adds pandas and SciPy as required dependencies alongside NumPy.
  Python 3.11 or later is required.
- Install the optional `plot` extra for Matplotlib figures. Plot fitted
  survival, elasticity, hazard and exposure, or compare curves side by side.
- Run the [documentation](https://tynegr.github.io/survprice/) examples
  as standalone notebook cells. The guides cover parameter units, price
  boundaries and models that share a local elasticity but predict different
  changes in demand. The bundled agent guide includes an offline JSON example.

## 0.1.0a1

- Set up the typed Python package, documentation, and continuous integration.
- Evaluate exponential survival, log survival, hazard, elasticity, and demand
  ratios for scalar and array prices at a supplied rate.
- Bundle an offline Markdown guide with a tested JSON example for AI agents.
