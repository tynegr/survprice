# Changelog

## Unreleased

- Copy any README or guide example directly into a notebook cell. CI checks
  the code, expected results and plots against the installed wheel.
- Plot fitted survival, point elasticity, hazard and exposure with the optional
  Matplotlib extra. Compare distributions side by side or draw individual panels
  on existing axes.
- Compare distributions on the same sales history with `compare_distributions`.
  Inspect each fit, compare point elasticities at one or more prices, and
  see which families could not be estimated and why.
- Fit all six distributions to historical sales through `PriceSurvival.fit`.
  Omit parameters to estimate them and supply values to hold them fixed.
- Add price binning, exposure normalization, weighted isotonic regression
  and log-scale fitting with a free intercept. Estimation uses pandas and SciPy.
- Expose per-bin curves, diagnostics, relative survival, point and midpoint
  arc elasticity, and extrapolation warnings. Include an offline JSON example.

- Add Uniform, Pareto, Logistic, Weibull, and LogLogistic models with the same
  scalar and array methods as Exponential.
- Document parameter units, price boundaries, and differences between curves
  with identical local elasticity.

## 0.1.0a1

- Set up the typed Python package, documentation, and continuous integration.
- Evaluate exponential survival, log survival, hazard, elasticity, and demand
  ratios for scalar and array prices at a supplied rate.
- Bundle an offline Markdown guide with a tested JSON example for AI agents.
