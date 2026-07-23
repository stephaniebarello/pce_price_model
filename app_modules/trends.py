"""Simple log-linear trend extrapolation, used as reference lines on the
10-year projection chart.

A straight line fitted to log y is constant-growth extrapolation: the slope is
the average log growth rate over the fitted window. Two windows are useful
context for a long projection:

  * full sample  — the whole 1959-2025 history, including the 1970s inflation
  * post-1980    — excludes that episode, so it reflects the disinflation era

These are reference lines, not forecasts from the horse race, and the chart
draws them without markers so they read differently from the model paths.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MIN_TREND_OBS = 5


def fit_log_trend(
    y_log: pd.Series,
    index: pd.DatetimeIndex,
    start_year: int | None = None,
) -> pd.Series | None:
    """Fit log y on a time trend and evaluate it over `index`.

    ``start_year`` restricts the FIT to observations from that year onward; the
    line is still evaluated across the whole of ``index`` so it extends through
    the forecast window. Returns None when there is too little data to fit.
    """
    y = y_log.dropna()
    if start_year is not None:
        y = y[y.index.year >= start_year]
    if len(y) < MIN_TREND_OBS:
        return None

    # Regress on calendar year so the fitted line can be evaluated at any date.
    x = y.index.year.values.astype(float)
    slope, intercept = np.polyfit(x, y.values.astype(float), 1)

    xs = pd.DatetimeIndex(index).year.values.astype(float)
    return pd.Series(intercept + slope * xs, index=pd.DatetimeIndex(index))


def annual_growth_pct(y_log: pd.Series, start_year: int | None = None) -> float | None:
    """Average annual growth implied by the fitted trend slope, in percent."""
    y = y_log.dropna()
    if start_year is not None:
        y = y[y.index.year >= start_year]
    if len(y) < MIN_TREND_OBS:
        return None
    x = y.index.year.values.astype(float)
    slope, _ = np.polyfit(x, y.values.astype(float), 1)
    return float(100.0 * (np.exp(slope) - 1.0))
