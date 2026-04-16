"""OLS forecaster: log y_t = b0 + b1 log y_{t-1} + b2 log y_{t-2} + b3 log pce_t.

Two-stage: forecast log_pce via its own AR(2) OLS first, then plug into main.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm


@dataclass
class OLSResult:
    model: sm.regression.linear_model.RegressionResultsWrapper
    pce_model: sm.regression.linear_model.RegressionResultsWrapper | None
    fitted_log: pd.Series  # in-sample fitted values (log space), indexed by ds
    forecast_log: pd.Series  # out-of-sample forecast (log space), indexed by ds
    pce_forecast_log: pd.Series | None  # log_pce forecast used (for main eq)


def _fit_ar2_ols(log_y: pd.Series) -> sm.regression.linear_model.RegressionResultsWrapper:
    """Fit log_y_t = a0 + a1 log_y_{t-1} + a2 log_y_{t-2}."""
    df = pd.DataFrame({"y": log_y})
    df["l1"] = df["y"].shift(1)
    df["l2"] = df["y"].shift(2)
    df = df.dropna()
    X = sm.add_constant(df[["l1", "l2"]])
    return sm.OLS(df["y"], X).fit()


def _forecast_ar2(
    model: sm.regression.linear_model.RegressionResultsWrapper,
    history: list[float],
    horizon: int,
) -> list[float]:
    """Recursive forecast using an AR(2) OLS model."""
    a0, a1, a2 = model.params["const"], model.params["l1"], model.params["l2"]
    hist = list(history)
    preds: list[float] = []
    for _ in range(horizon):
        yh = a0 + a1 * hist[-1] + a2 * hist[-2]
        preds.append(yh)
        hist.append(yh)
    return preds


def _fit_ols_with_pce(log_y: pd.Series, log_pce: pd.Series) -> sm.regression.linear_model.RegressionResultsWrapper:
    df = pd.DataFrame({"y": log_y, "pce": log_pce})
    df["l1"] = df["y"].shift(1)
    df["l2"] = df["y"].shift(2)
    df = df.dropna()
    X = sm.add_constant(df[["l1", "l2", "pce"]])
    return sm.OLS(df["y"], X).fit()


def forecast_ols(
    train_y_log: pd.Series,
    train_pce_log: pd.Series,
    horizon: int,
    future_pce_log: pd.Series | None = None,
) -> OLSResult:
    """Main OLS forecaster.

    train_y_log / train_pce_log: aligned series indexed by ds (timestamps).
    If future_pce_log is provided (aligned with forecast dates), use it;
    otherwise fit AR(2) on PCE and forecast it first.
    """
    # 1. PCE forecast if not provided
    pce_model = None
    if future_pce_log is None:
        pce_model = _fit_ar2_ols(train_pce_log)
        pce_hist = train_pce_log.dropna().values.tolist()
        pce_fc_values = _forecast_ar2(pce_model, pce_hist, horizon)
        # Build date index for forecast: annual ds extending from last train date
        last_year = train_pce_log.index[-1].year
        fc_idx = pd.to_datetime([f"{last_year + i + 1}-01-01" for i in range(horizon)])
        pce_forecast_log = pd.Series(pce_fc_values, index=fc_idx, name="log_pce_fc")
    else:
        pce_forecast_log = future_pce_log.copy()

    # 2. Fit main equation on training data
    main_model = _fit_ols_with_pce(train_y_log, train_pce_log)

    # 3. In-sample fitted values (log)
    fitted_log = pd.Series(main_model.fittedvalues.values, index=main_model.fittedvalues.index, name="fitted_log")
    # Reindex to align with training dates
    df_tr = pd.DataFrame({"y": train_y_log, "pce": train_pce_log})
    df_tr["l1"] = df_tr["y"].shift(1)
    df_tr["l2"] = df_tr["y"].shift(2)
    df_tr = df_tr.dropna()
    fitted_log.index = df_tr.index

    # 4. Recursive out-of-sample forecast
    b0 = main_model.params["const"]
    b1 = main_model.params["l1"]
    b2 = main_model.params["l2"]
    b3 = main_model.params["pce"]
    y_hist = train_y_log.dropna().values.tolist()
    fc_values = []
    for i in range(horizon):
        pce_i = pce_forecast_log.iloc[i]
        yh = b0 + b1 * y_hist[-1] + b2 * y_hist[-2] + b3 * pce_i
        fc_values.append(yh)
        y_hist.append(yh)
    forecast_log = pd.Series(fc_values, index=pce_forecast_log.index, name="y_pred_log")

    return OLSResult(
        model=main_model,
        pce_model=pce_model,
        fitted_log=fitted_log,
        forecast_log=forecast_log,
        pce_forecast_log=pce_forecast_log,
    )
