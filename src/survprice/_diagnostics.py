"""Fit diagnostics shared by Python warnings and machine-readable reports."""

import warnings
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from ._fitting import FLOOR, _center
from .distributions._base import Array


class ZeroSalesWarning(UserWarning):
    """Eligible zero counts can make log fits sensitive to the floor."""


class IsotonicWarning(UserWarning):
    """The overall log trend declines only after isotonic pooling."""


class LimitedPriceDataWarning(UserWarning):
    """There are no residual degrees of freedom to assess fit."""


@dataclass(frozen=True)
class Notice:
    category: type[UserWarning]
    code: str
    message: str
    prices: tuple[float, ...]

    def record(self) -> dict[str, object]:
        return {
            "code": self.code,
            "message": self.message,
            "affected_prices": list(self.prices),
        }


def emit(notices: Iterable[Notice]) -> None:
    """Emit shared warnings just once when comparing several models."""
    for notice in dict.fromkeys(notices):
        warnings.warn(notice.message, notice.category, stacklevel=3)


def fit_notices(
    prices: Array,
    empirical: Array,
    exposure: Array,
    log_target: Array | None,
    monotonic: bool,
    free_count: int,
) -> tuple[Notice, ...]:
    """Diagnose the eligible bins without refitting or selecting a model."""
    notices = []
    zeros = empirical == 0
    if log_target is not None and np.any(zeros):
        notices.append(
            Notice(
                ZeroSalesWarning,
                "zero_sales",
                f"Zero sales at {int(zeros.sum())} of {len(prices)} eligible prices. "
                "The log floor can affect elasticity. For counts try method='poisson'.",
                tuple(prices[zeros].tolist()),
            )
        )
    if log_target is not None and monotonic:
        weights = exposure / np.max(exposure)
        x = _center((prices - prices[0]) / (prices[-1] - prices[0]), weights)
        raw = np.log(np.maximum(empirical, FLOOR))
        raw_trend = np.sum(weights * x * _center(raw, weights))
        pooled_trend = np.sum(weights * x * _center(log_target, weights))
        if raw_trend >= 0 and pooled_trend < 0:
            notices.append(
                Notice(
                    IsotonicWarning,
                    "isotonic_reversal",
                    "The weighted log demand trend declines only after isotonic smoothing. "
                    "Inspect fit.curve before interpreting elasticity.",
                    tuple(prices[raw != log_target].tolist()),
                )
            )
    if len(prices) == free_count + 1:
        notices.append(
            Notice(
                LimitedPriceDataWarning,
                "limited_price_data",
                f"{len(prices)} eligible prices and {free_count + 1} fitted parameters "
                "including the demand scale. No residual degrees of freedom to assess fit.",
                tuple(prices.tolist()),
            )
        )
    return tuple(notices)
