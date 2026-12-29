---
title: Exponential demand curve and price elasticity
description: Calculate point elasticity and the demand ratio for a price change with a known exponential rate. Check units, formulas and numerical limits.
---

# Exponential demand curve and price elasticity

Use this model when the same absolute price increase should reduce demand
by the same fraction at every starting price.

## Definition

For price `p ≥ 0` and rate `r > 0`, survival is `S(p) = exp(−r p)`.
If willingness to pay follows this distribution, survival is the probability
of willingness to pay at least `p`. The implied demand curve is proportional
to survival when the potential audience is constant.

| Method | Derivation | Output |
| --- | --- | --- |
| `log_survival(p)` | log S(p) = −r p | Log probability |
| `survival(p)` | exp(log S(p)) | Probability |
| `hazard(p)` | −d log S(p) / dp = r | Inverse price units |
| `elasticity(p)` | p d log S(p) / dp = −r p | Dimensionless local elasticity |
| `demand_ratio(p, q)` | S(q) / S(p) = exp(r (p − q)) | Multiplier from p to q |

Elasticity at zero is the right-hand limit. A finite price change calls for
the ratio. At rate 0.01 and price 100, elasticity is −1. Moving to 110 gives
a multiplier of about 0.9048, or a decrease of about 9.52%.

## Numerical limits

Prices and rates must be finite. Prices use the same currency unit, and the
rate uses its reciprocal. Calculations use float64. Very small probabilities
can round to zero. Use log survival for the tail. The ratio uses the price
difference directly so it remains defined when both probabilities round to
zero. An output too large for float64 raises `FloatingPointError`.
