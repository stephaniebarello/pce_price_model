"""Evaluation metrics for the forecasting horse race."""

from __future__ import annotations

import numpy as np
import pandas as pd


def mae(actual: np.ndarray, pred: np.ndarray) -> float:
    a, p = np.asarray(actual, dtype=float), np.asarray(pred, dtype=float)
    mask = np.isfinite(a) & np.isfinite(p)
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs(a[mask] - p[mask])))


def rmse(actual: np.ndarray, pred: np.ndarray) -> float:
    a, p = np.asarray(actual, dtype=float), np.asarray(pred, dtype=float)
    mask = np.isfinite(a) & np.isfinite(p)
    if not mask.any():
        return float("nan")
    return float(np.sqrt(np.mean((a[mask] - p[mask]) ** 2)))


def align_series(actual: pd.Series, pred: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Inner-join on index, return numpy arrays."""
    joined = pd.concat([actual.rename("a"), pred.rename("p")], axis=1).dropna()
    return joined["a"].values, joined["p"].values


def in_sample_metrics(actual_log: pd.Series, fitted_log: pd.Series) -> dict:
    if len(fitted_log) == 0:
        return {"is_mae": np.nan, "is_rmse": np.nan}
    a, p = align_series(actual_log, fitted_log)
    return {"is_mae": mae(a, p), "is_rmse": rmse(a, p)}


def out_sample_metrics(actual_log: pd.Series, forecast_log: pd.Series) -> dict:
    if len(forecast_log) == 0:
        return {"oos_mae": np.nan, "oos_rmse": np.nan}
    a, p = align_series(actual_log, forecast_log)
    return {"oos_mae": mae(a, p), "oos_rmse": rmse(a, p)}
