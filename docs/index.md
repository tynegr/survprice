---
title: Price Elasticity in Python
description: Estimate price elasticity with survival analysis in Python. Compare six curves for demand, conversion, retention and other metrics using pandas.
prepend: PYPI.md
---

## Where to start

- **I have sales data.** [Fit a curve](estimation.md) and check which prices contributed to the estimate.
- **I have visits and purchases.** [Estimate the price elasticity of conversion](conversion.md) when traffic varies by price.
- **I track subscription renewals.** [Check whether the model fits your metric](conversion.md#which-other-metrics-can-i-use) and choose the right denominator.
- **How is elasticity calculated?** [Derive the fitted rate and elasticity](mathematics.md) from four observed prices.
- **Which distribution should I use?** [Match the sales pattern to a curve](distributions.md) or [compare several on the same history](estimation.md#compare-distributions-on-one-history).
- **Two models have similar R² but different elasticities.** [Check the models near your price](distributions.md#when-two-curves-fit-equally-well) and see what to report if the evidence is inconclusive.
- **I want to see the curves.** [Plot demand and elasticity](plotting.md) across the observed prices.
- **I know the parameters.** [Calculate a price change](exponential.md) directly.
- **I'm building an AI agent.** [Check inputs and return JSON](agents.md).

For a text version, use the [documentation index](llms.txt) or the
[complete guide in Markdown](llms-full.txt).
