"""Random walk with drift — the benchmark every other method must beat.

    log y_t = log y_{t-1} + mu + e_t,    mu = mean(dlog y) over the training sample

Forecast h steps ahead is therefore log y_T + h*mu, a straight line in log space
(constant-growth extrapolation). This is the standard floor for forecasting a
trending price index: it is what you get from assuming the average historical
inflation rate continues. A method that cannot beat it is not adding value.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class NaiveResult:
    drift: float
    sigma: float
    fitted_log: pd.Series
    forecast_log: pd.Series
    aic: float | None
    bic: float | None


def forecast_naive(train_y_log: pd.Series, horizon: int) -> NaiveResult:
    """Fit a random walk with drift in log space and forecast `horizon` steps."""
    y = train_y_log.dropna()
    if len(y) < 3:
        raise ValueError(f"Series too short for a random walk with drift (n={len(y)}).")

    d = y.diff().dropna()
    drift = float(d.mean())

    # One-step-ahead in-sample fit: yhat_t = y_{t-1} + mu
    fitted_log = (y.shift(1) + drift).dropna().rename("fitted_log")

    last_year = y.index[-1].year
    fc_idx = pd.DatetimeIndex([pd.Timestamp(f"{last_year + i + 1}-01-01") for i in range(horizon)])
    forecast_log = pd.Series(
        [float(y.iloc[-1]) + drift * (i + 1) for i in range(horizon)],
        index=fc_idx,
        name="y_pred_log",
    )

    # Gaussian likelihood of the drift model, for an AIC/BIC comparable to the
    # other differenced specifications (2 parameters: drift and sigma).
    resid = (d - drift).values
    n = len(resid)
    sse = float(resid @ resid)
    if n > 0 and sse > 0:
        sigma2 = sse / n
        loglik = -0.5 * n * (np.log(2 * np.pi * sigma2) + 1.0)
        k = 2
        aic = float(-2 * loglik + 2 * k)
        bic = float(-2 * loglik + np.log(n) * k)
        sigma = float(np.sqrt(sigma2))
    else:
        aic = bic = None
        sigma = 0.0

    return NaiveResult(
        drift=drift,
        sigma=sigma,
        fitted_log=fitted_log,
        forecast_log=forecast_log,
        aic=aic,
        bic=bic,
    )
