"""Turn one product's sales history into exposure-weighted price bins."""

from typing import Literal

import numpy as np
import pandas as pd
from scipy.optimize import isotonic_regression

from .distributions._base import Array

Binning = Literal["auto", "exact", "quantile", "uniform"]
FLOOR = 1e-6


def _numbers(data: pd.DataFrame, name: str) -> Array:
    column = data[name]
    if column.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain real numbers.")
    values = column.to_numpy(dtype=np.float64, na_value=np.nan)
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError(f"{name} must be finite and nonnegative.")
    return values


def _groups(prices: Array, binning: Binning, n_bins: int) -> Array:
    rounded = np.round(prices, 2)
    count = len(np.unique(rounded))
    if binning == "exact" or (binning == "auto" and count <= n_bins):
        return rounded
    split = pd.cut if binning == "uniform" else pd.qcut
    return np.asarray(split(prices, min(n_bins, count), labels=False, duplicates="drop"))


def observations(
    data: pd.DataFrame, price: str, quantity: str, time: str | None, exposure: str | None
) -> pd.DataFrame:
    """Validate the selected columns and give them a fresh positional index."""
    if time is not None and exposure is not None:
        raise ValueError("Choose either time or exposure to measure availability.")
    names = [name for name in (price, quantity, time, exposure) if name is not None]
    if len(set(names)) != len(names):
        raise ValueError("Use distinct columns for each input.")
    for name in names:
        if list(data.columns).count(name) != 1:
            raise ValueError(f"Expected one column named {name!r}.")
    rows = pd.DataFrame({"price": _numbers(data, price), "quantity": _numbers(data, quantity)})
    if rows.empty:
        raise ValueError("At least one sales observation is required.")
    if time is not None:
        if data[time].isna().any():
            raise ValueError("time cannot contain missing periods.")
        rows["exposure"] = data[time].to_numpy()
    elif exposure is not None:
        durations = _numbers(data, exposure)
        if np.any(durations == 0):
            raise ValueError("exposure must be positive.")
        rows["exposure"] = durations
    else:
        rows["exposure"] = 1.0
    return rows


def empirical_curve(
    rows: pd.DataFrame,
    *,
    count_periods: bool,
    binning: Binning,
    n_bins: int,
    min_exposure: float,
    monotonic: bool,
    floor: float = FLOOR,
) -> pd.DataFrame:
    """Pool repeated prices, then project eligible relative demand onto decreasing curves."""
    groups = _groups(rows["price"].to_numpy(), binning, n_bins)
    # Pandas reducers differ in whether they warn on overflow. Check totals explicitly.
    with np.errstate(over="ignore", invalid="ignore"):
        curve = (
            rows.groupby(groups)
            .agg(
                price=("price", "mean"),
                quantity=("quantity", "sum"),
                exposure=("exposure", "nunique" if count_periods else "sum"),
            )
            .reset_index(drop=True)
        )
        curve["demand"] = curve["quantity"] / curve["exposure"]
    if not np.isfinite(curve.to_numpy()).all():
        raise FloatingPointError("Nonfinite aggregated price, exposure or demand.")
    valid = curve["exposure"] >= min_exposure
    if valid.sum() < 2:
        raise ValueError("Need at least two price bins meeting min_exposure.")
    curve["is_valid"] = valid
    peak = curve["demand"].max()
    if peak == 0:
        raise ValueError("Need positive sales to estimate relative demand.")
    curve["empirical_survival"] = curve["demand"] / peak
    curve["isotonic_survival"] = np.nan
    if monotonic:
        pooled = isotonic_regression(
            curve.loc[valid, "empirical_survival"].to_numpy(),
            weights=curve.loc[valid, "exposure"].to_numpy(),
            increasing=False,
        )
        curve.loc[valid, "isotonic_survival"] = np.clip(pooled.x, floor, 1)
    return curve
