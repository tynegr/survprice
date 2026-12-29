"""Turn one product's sales history into exposure-weighted price bins."""

from collections.abc import Iterable
from typing import Literal

import numpy as np
import pandas as pd

from ._fitting import FLOOR, pooled_survival
from .distributions._base import Array

Binning = Literal["auto", "exact", "quantile", "uniform"]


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


def _units(
    rows: pd.DataFrame, indices: Iterable[np.ndarray], valid: np.ndarray, count_periods: bool
) -> tuple[Array, ...] | None:
    """Snapshot only eligible quantity/exposure pairs, without period identifiers."""
    prices = rows["price"].round(2).to_numpy()
    quantity = rows["quantity"].to_numpy()
    exposure = rows["exposure"].to_numpy()
    units = []
    for idx, keep in zip(indices, valid, strict=True):
        if not keep:
            continue
        if len(idx) < 2 or np.ptp(prices[idx]) > 0:
            return None
        if count_periods:
            # A period selected twice counts twice even when its label is the same.
            periods, labels = pd.factorize(exposure[idx])
            if len(labels) < 2:
                return None
            totals = np.bincount(periods, weights=quantity[idx])
            pairs = np.column_stack((totals, np.ones_like(totals)))
        else:
            pairs = np.column_stack((quantity[idx], exposure[idx]))
        units.append(np.asarray(pairs, dtype=np.float64))
    return tuple(units)


def empirical_curve(
    rows: pd.DataFrame,
    *,
    count_periods: bool,
    binning: Binning,
    n_bins: int,
    min_exposure: float | None,
    monotonic: bool,
    floor: float = FLOOR,
) -> tuple[pd.DataFrame, tuple[Array, ...] | None]:
    """Pool repeated prices, then project eligible relative demand onto decreasing curves."""
    groups = rows.groupby(_groups(rows["price"].to_numpy(), binning, n_bins))
    # Pandas reducers differ in whether they warn on overflow. Check totals explicitly.
    with np.errstate(over="ignore", invalid="ignore"):
        curve = groups.agg(
            price=("price", "mean"),
            quantity=("quantity", "sum"),
            exposure=("exposure", "nunique" if count_periods else "sum"),
        ).reset_index(drop=True)
        curve["demand"] = curve["quantity"] / curve["exposure"]
    if not np.isfinite(curve.to_numpy()).all():
        raise FloatingPointError("Nonfinite aggregated price, exposure or demand.")
    valid = curve["exposure"] >= (0 if min_exposure is None else min_exposure)
    if valid.sum() < 2:
        raise ValueError("Need at least two price bins meeting min_exposure.")
    curve["is_valid"] = valid
    peak = curve.loc[valid, "demand"].max()
    if peak == 0:
        raise ValueError(
            "Need positive sales in the eligible bins to estimate relative demand."
        )
    curve["empirical_survival"] = curve["demand"] / peak
    curve["isotonic_survival"] = np.nan
    if monotonic:
        curve.loc[valid, "isotonic_survival"] = pooled_survival(
            curve.loc[valid, "empirical_survival"].to_numpy(),
            curve.loc[valid, "exposure"].to_numpy(),
            floor,
        )
    units = None
    if len(rows) >= 2 * valid.sum():
        units = _units(rows, groups.indices.values(), valid.to_numpy(), count_periods)
    return curve, units
