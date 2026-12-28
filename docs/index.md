# SurvPrice

SurvPrice helps analysts and AI agents study price elasticity in Python.
A survival curve describes the share of potential buyers whose willingness to
pay reaches a given price. If the potential audience stays constant, the ratio
of two survival values gives the model's relative change in demand.

## Where to start

- **I have sales data.** [Fit a curve](estimation.md) and check which prices contributed to the estimate.
- **How is elasticity calculated?** [Derive the fitted rate and elasticity](mathematics.md) from four observed prices.
- **Which distribution should I use?** [Match the sales pattern to a curve](distributions.md) or [compare several on the same history](estimation.md#compare-distributions-on-one-history).
- **Two models have similar R² but different elasticities.** [Check the models near your price](distributions.md#when-two-curves-fit-equally-well) and see what to report if the evidence is inconclusive.
- **I want to see the curves.** [Plot demand and elasticity](plotting.md) across the observed prices.
- **I know the parameters.** [Calculate a price change](exponential.md) directly.
- **I'm building an AI agent.** [Check inputs and return JSON](agents.md).
