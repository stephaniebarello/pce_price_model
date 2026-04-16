"""ARDL forecaster with stationarity-aware treatment, BP breaks, BIC lag, BG check.

Pipeline (per user spec / notebook template):
1. Test stationarity of log y (ADF, KPSS, LS).
2. If LS says stationary or (ADF + KPSS) concur -> keep levels; else difference.
3. Detect BP breaks via ruptures.Pelt.
   - Pre-2020 break  -> DT (trend shift) dummy.
   - Post-2020 break -> DU (level shift) dummy.
4. Fit statsmodels.tsa.ardl.ARDL(y, lags=p, exog=[log_pce, break_dummies])
   with exog lag order 0 (contemporaneous only) — loop p in [1, MAX_AR], pick min BIC.
5. Breusch-Godfrey on residuals; if p < 0.05 bump p by +2, refit, cap at MAX_AR_BG.
6. Forecast: supply future exog = [future_log_pce, break_dummies extended].
"""

from __future__ import annotations

from dataclasses import dataclass, field
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.ardl import ARDL
from statsmodels.stats.diagnostic import acorr_breusch_godfrey

from .stationarity import test_stationarity, StationarityVerdict
from .breaks import detect_breaks, make_break_dummies, BREAK_CUTOFF
from .ols_forecaster import _fit_ar2_ols, _forecast_ar2

MAX_AR = 4         # annual data: cap at 4 lags
MAX_AR_BG = 6      # BG auto-bump cap
BG_LAG = 2


@dataclass
class ARDLResult:
    model: object                               # statsmodels ARDLResults
    stationarity: StationarityVerdict
    differenced: bool
    breakpoints: list
    chosen_lags: int
    bg_pvalue: float
    bg_passed: bool
    fitted_log: pd.Series                       # fitted values in LOG space, by ds
    forecast_log: pd.Series                     # OOS forecast in LOG space, by ds
    pce_forecast_log: pd.Series | None
    exog_cols: list = field(default_factory=list)


def _build_break_exog(
    history_index: pd.DatetimeIndex,
    forecast_index: pd.DatetimeIndex,
    breakpoints: list[pd.Timestamp],
) -> pd.DataFrame:
    """Construct break dummies spanning the full history + forecast window."""
    full_index = history_index.append(forecast_index)
    return make_break_dummies(full_index, breakpoints, cutoff=BREAK_CUTOFF,
                              late_model="level_only", early_model="trend_only")


def _select_lag_bic(y: pd.Series, exog: pd.DataFrame | None, max_ar: int = MAX_AR) -> int:
    best_bic = np.inf
    best_p = 1
    order = {col: 0 for col in exog.columns} if exog is not None else None
    for p in range(1, max_ar + 1):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if exog is not None:
                    mod = ARDL(endog=y, lags=p, exog=exog, order=order).fit()
                else:
                    mod = ARDL(endog=y, lags=p).fit()
            if mod.bic < best_bic:
                best_bic = mod.bic
                best_p = p
        except Exception:
            continue
    return best_p


def _fit_ardl(y: pd.Series, exog: pd.DataFrame | None, p: int):
    order = {col: 0 for col in exog.columns} if exog is not None else None
    if exog is not None:
        return ARDL(endog=y, lags=p, exog=exog, order=order).fit()
    return ARDL(endog=y, lags=p).fit()


def _run_bg(model, nlags: int = BG_LAG) -> float:
    try:
        stat, p_val, _, _ = acorr_breusch_godfrey(model, nlags=nlags)
        return float(p_val)
    except Exception:
        return np.nan


def forecast_ardl(
    train_y_log: pd.Series,
    train_pce_log: pd.Series,
    horizon: int,
    future_pce_log: pd.Series | None = None,
    is_pce_series: bool = False,
) -> ARDLResult:
    """Fit ARDL on log-level series with optional PCE exogenous regressor.

    If ``is_pce_series`` is True (forecasting PCE itself), no PCE exog is used.
    """
    # 1. Stationarity
    sv = test_stationarity(train_y_log)
    differenced = sv.verdict == "non_stationary"

    # 2. Break detection on levels (always on log levels, per notebook template)
    bps = detect_breaks(train_y_log)

    # 3. Build exogenous regressors for training
    # Use the union of history index + forecast dates for dummies so we can extend.
    last_year = train_y_log.index[-1].year
    future_idx = pd.DatetimeIndex([pd.Timestamp(f"{last_year + i + 1}-01-01") for i in range(horizon)])
    break_exog_full = _build_break_exog(train_y_log.index, future_idx, bps)

    # PCE forecast (needed in exog for forecasting, if this is a non-PCE series)
    pce_forecast_log = None
    if not is_pce_series:
        if future_pce_log is None:
            pce_ar2 = _fit_ar2_ols(train_pce_log)
            hist = train_pce_log.dropna().values.tolist()
            pce_fc = _forecast_ar2(pce_ar2, hist, horizon)
            pce_forecast_log = pd.Series(pce_fc, index=future_idx, name="log_pce")
        else:
            pce_forecast_log = future_pce_log.copy()
            pce_forecast_log.index = future_idx  # coerce alignment

        pce_full = pd.concat([
            pd.Series(train_pce_log.values, index=train_y_log.index, name="log_pce"),
            pd.Series(pce_forecast_log.values, index=future_idx, name="log_pce"),
        ])
        exog_full = pd.concat([pce_full.to_frame("log_pce"), break_exog_full], axis=1)
    else:
        exog_full = break_exog_full

    if not isinstance(exog_full, pd.DataFrame) or exog_full.shape[1] == 0:
        exog_full = None

    # 4. Possibly difference the target
    if differenced:
        y_mod = train_y_log.diff().dropna()
        if exog_full is not None:
            exog_train = exog_full.loc[y_mod.index]
            exog_future = exog_full.loc[future_idx]
        else:
            exog_train = None
            exog_future = None
    else:
        y_mod = train_y_log.copy()
        if exog_full is not None:
            exog_train = exog_full.loc[y_mod.index]
            exog_future = exog_full.loc[future_idx]
        else:
            exog_train = None
            exog_future = None

    # 5. Lag selection
    best_p = _select_lag_bic(y_mod, exog_train, max_ar=MAX_AR)
    model = _fit_ardl(y_mod, exog_train, best_p)

    # 6. BG check / bump
    bg_p = _run_bg(model)
    bg_passed = np.isnan(bg_p) or bg_p >= 0.05
    attempts = 0
    while not bg_passed and best_p + 2 <= MAX_AR_BG and attempts < 3:
        best_p += 2
        try:
            model = _fit_ardl(y_mod, exog_train, best_p)
            bg_p = _run_bg(model)
            bg_passed = np.isnan(bg_p) or bg_p >= 0.05
        except Exception:
            break
        attempts += 1

    # 7. Forecast
    fc_raw = model.forecast(steps=horizon, exog=exog_future)
    # statsmodels returns ndarray / Series; coerce
    fc_values = np.asarray(fc_raw).reshape(-1)[:horizon]

    if differenced:
        # model fits diffs -> reconstruct levels in log
        last_level = train_y_log.iloc[-1]
        level_preds = last_level + np.cumsum(fc_values)
        forecast_log = pd.Series(level_preds, index=future_idx, name="y_pred_log")

        fitted_diff = model.fittedvalues
        # Integrate fitted diffs against the in-sample levels (anchored at start)
        # Easier: fitted_log[t] = y_log[t-1] + fitted_diff[t]
        fitted_log = pd.Series(index=fitted_diff.index, dtype=float)
        for t in fitted_diff.index:
            prev = train_y_log.loc[:t].iloc[-2] if len(train_y_log.loc[:t]) >= 2 else np.nan
            fitted_log.loc[t] = prev + fitted_diff.loc[t]
        fitted_log.name = "fitted_log"
    else:
        forecast_log = pd.Series(fc_values, index=future_idx, name="y_pred_log")
        fitted_log = pd.Series(model.fittedvalues.values,
                               index=model.fittedvalues.index, name="fitted_log")

    return ARDLResult(
        model=model,
        stationarity=sv,
        differenced=differenced,
        breakpoints=bps,
        chosen_lags=best_p,
        bg_pvalue=bg_p,
        bg_passed=bg_passed,
        fitted_log=fitted_log,
        forecast_log=forecast_log,
        pce_forecast_log=pce_forecast_log,
        exog_cols=list(exog_train.columns) if exog_train is not None else [],
    )
