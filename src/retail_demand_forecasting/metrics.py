"""Forecast accuracy metrics used across the project."""

import numpy as np
import numpy.typing as npt


def _as_arrays(*arrays: npt.ArrayLike) -> list[npt.NDArray[np.float64]]:
    """Convert inputs to float arrays and check they all have the same shape."""
    out = [np.asarray(a, dtype=float) for a in arrays]  # lists, Series, arrays -> float arrays
    if len({a.shape for a in out}) != 1:  # a set of shapes: more than one = mismatch
        raise ValueError(f"inputs must have the same shape, got {[a.shape for a in out]}")
    return out


def wmae(y: npt.ArrayLike, y_hat: npt.ArrayLike, w: npt.ArrayLike) -> float:
    """Weighted mean absolute error: sum(w * |y - y_hat|) / sum(w). The competition metric."""
    y_, y_hat_, w_ = _as_arrays(y, y_hat, w)
    return float(np.sum(w_ * np.abs(y_ - y_hat_)) / np.sum(w_))


def wape(y: npt.ArrayLike, y_hat: npt.ArrayLike) -> float:
    """Weighted absolute percentage error: sum(|y - y_hat|) / sum(y)."""
    y_, y_hat_ = _as_arrays(y, y_hat)
    return float(np.sum(np.abs(y_ - y_hat_)) / np.sum(y_))


def bias(y: npt.ArrayLike, y_hat: npt.ArrayLike) -> float:
    """Relative bias: sum(y_hat) / sum(y) - 1. Positive means over-forecasting."""
    y_, y_hat_ = _as_arrays(y, y_hat)
    return float(np.sum(y_hat_) / np.sum(y_) - 1)
