"""Reproduce the low-volume, five-price experiment in docs/methods.md."""

import logging

import numpy as np
import pandas as pd

from survprice import PriceSurvival
from survprice.distributions import Exponential, Logistic, LogLogistic, Pareto, Uniform, Weibull

# All six generators have elasticity -2 at 500. The upper price for Uniform
# is 750. Both sigmoids have midpoint 500. Weibull has shape 2 and scale 500.
PRICES = np.arange(300.0, 701.0, 100.0)
X = PRICES / 500
GENERATORS = (
    (Exponential(), np.exp(-2 * (X - 1))),
    (Pareto(), X**-2),
    (Uniform(), 1 - 2 * (X - 1)),
    (Weibull(), np.exp(1 - X**2)),
    (Logistic(), 2 / (1 + np.exp(4 * (X - 1)))),
    (LogLogistic(), 2 / (1 + X**4)),
)


def main() -> None:
    for index, (family, ratio) in enumerate(GENERATORS):
        models = [
            PriceSurvival(distribution=family, monotonic=False),
            PriceSurvival(distribution=family),
            PriceSurvival(distribution=family, method="poisson"),
        ]
        rows = []
        for block in range(20):
            rng = np.random.default_rng([240517, 1, index, block])
            for counts in rng.poisson(5 * ratio, size=(100, len(PRICES))):
                sales = pd.DataFrame({"p": PRICES, "y": counts, "days": 5})
                try:
                    estimates = [
                        model.fit(sales, price="p", quantity="y", exposure="days").elasticity(
                            500
                        )
                        for model in models
                    ]
                except (ValueError, FloatingPointError, OverflowError, np.linalg.LinAlgError):
                    # Only compare observations with all three estimates available.
                    continue
                rows.append(estimates)
        mae = np.abs(np.asarray(rows) + 2).mean(axis=0)
        logging.info(
            "%s  raw %.3f  isotonic %.3f  Poisson %.3f  shared %d/2000",
            type(family).__name__,
            *mae,
            len(rows),
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
