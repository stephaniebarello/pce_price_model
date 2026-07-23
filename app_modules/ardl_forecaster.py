"""ARDL forecaster with stationarity-aware treatment, BP breaks, BIC lag, BG check.

Pipeline:
1. Test stationarity of log y (ADF, KPSS, LS).
2. If LS says stationary or (ADF + KPSS) concur -> keep levels; else difference.
3. Detect BP breaks via ruptures.Pelt.
   - Pre-2020 break  -> DT (trend shift) dummy.
   - Post-2020 break -> DU (level shift) dummy.
4. Fit statsmodels.tsa.ardl.ARDL(y, lags=p, exog=[log_pce, break_dummies]),
   searching p in [1, MAX_AR] jointly with the distributed-lag order q on
   log_pce in [0, MAX_DL], picking the minimum-BIC pair. Break dummies are
   always order 0.
5. Breusch-Godfrey on residuals; if p < 0.05 bump p by +2, refit, cap at MAX_AR_BG.
6. Forecast: supply future exog = [future_log_pce, break_dummies extended].

Differencing consistency
------------------------
When step 2 differences the target, EVERY exogenous regressor is differenced
with it, so the equation is estimated entirely in first differences:

    levels:      log y_t  ~ log y_{t-1..} + log pce_{t-q..t} + DU + DT
    differenced: dlog y_t ~ dlog y_{t-1..} + dlog pce_{t-q..t} + dDU + dDT

Differencing turns a DU level-shift step into a one-period pulse and a DT
trend-shift ramp into a step, which is the exact transform of the levels spec.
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

MAX_AR = 4         # annual data: cap at 4 AR lags
MAX_DL = 2         # distributed-lag order on log_pce
MAX_AR_BG = 6      # BG auto-bump cap
BG_LAG = 2
PCE_COL = "log_pce"


@dataclass
class ARDLResult:
    model: object                               # statsmodels ARDLResults
    stationarity: StationarityVerdict
    differenced: bool
    breakpoints: list
    chosen_lags: int                            # AR order p
    dl_order: int                               # distributed-lag order q on log_pce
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


def _drop_degenerate(exog: pd.DataFrame | None, train_index) -> pd.DataFrame | None:
    """Drop exog columns that are constant over the estimation window.

    Differencing can flatten a dummy to all zeros (e.g. a break at the very
    first observation), which would make the design matrix singular.
    """
    if exog is None or exog.shape[1] == 0:
        return None
    in_sample = exog.loc[train_index]
    keep = [c for c in exog.columns if in_sample[c].nunique(dropna=True) > 1]
    if not keep:
        return None
    return exog[keep]


def _make_order(exog: pd.DataFrame | None, q: int) -> dict | None:
    """Lag order per exog column: q on log_pce, 0 on the break dummies."""
    if exog is None:
        return None
    return {col: (q if col == PCE_COL else 0) for col in exog.columns}


def _select_order_bic(
    y: pd.Series,
    exog: pd.DataFrame | None,
    max_ar: int = MAX_AR,
    max_dl: int = MAX_DL,
) -> tuple[int, int]:
    """Joint search over AR order p and distributed-lag order q, minimizing BIC."""
    has_pce = exog is not None and PCE_COL in exog.columns
    q_grid = range(max_dl + 1) if has_pce else [0]

    best_bic, best_p, best_q = np.inf, 1, 0
    for p in range(1, max_ar + 1):
        for q in q_grid:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    mod = ARDL(endog=y, lags=p, exog=exog,
                               order=_make_order(exog, q)).fit()
                if np.isfinite(mod.bic) and mod.bic < best_bic:
                    best_bic, best_p, best_q = mod.bic, p, q
            except Exception:
                continue
    return best_p, best_q


def _fit_ardl(y: pd.Series, exog: pd.DataFrame | None, p: int, q: int):
    return ARDL(endog=y, lags=p, exog=exog, order=_make_order(exog, q)).fit()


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
    ``future_pce_log`` supplies the exogenous PCE path over the forecast window
    (actual PCE for the conditional backtest, CBO-chained for the projection).
    """
    # 1. Stationarity
    sv = test_stationarity(train_y_log)
    differenced = sv.verdict == "non_stationary"

    # 2. Break detection on log levels
    bps = detect_breaks(train_y_log)

    # 3. Exogenous regressors spanning history + forecast window
    last_year = train_y_log.index[-1].year
    future_idx = pd.DatetimeIndex([pd.Timestamp(f"{last_year + i + 1}-01-01") for i in range(horizon)])
    break_exog_full = _build_break_exog(train_y_log.index, future_idx, bps)

    pce_forecast_log = None
    if not is_pce_series:
        if future_pce_log is None:
            raise ValueError(
                "future_pce_log is required for non-PCE series. Supply the actual "
                "PCE path (backtest) or the CBO-chained projection."
            )
        pce_forecast_log = pd.Series(
            np.asarray(future_pce_log, dtype=float)[:horizon], index=future_idx, name=PCE_COL
        )
        # Align PCE to the series' own index by DATE, not by position: some
        # categories start later than 1959 (e.g. Internet access begins 1987),
        # so the two series need not be the same length.
        pce_hist = train_pce_log.reindex(train_y_log.index).rename(PCE_COL)
        pce_full = pd.concat([pce_hist, pce_forecast_log])
        exog_full = pd.concat([pce_full.to_frame(PCE_COL), break_exog_full], axis=1)
    else:
        exog_full = break_exog_full

    if not isinstance(exog_full, pd.DataFrame) or exog_full.shape[1] == 0:
        exog_full = None

    # 4. Difference the target AND every exogenous regressor together.
    #    The concatenated index is contiguous annual, so a single .diff() maps
    #    log_pce -> dlog_pce, DU (step) -> pulse, DT (ramp) -> step.
    if differenced:
        y_mod = train_y_log.diff().dropna()
        exog_mod = exog_full.diff() if exog_full is not None else None
    else:
        y_mod = train_y_log.copy()
        exog_mod = exog_full

    exog_mod = _drop_degenerate(exog_mod, y_mod.index)
    if exog_mod is not None:
        exog_train = exog_mod.loc[y_mod.index]
        exog_future = exog_mod.loc[future_idx]
    else:
        exog_train = None
        exog_future = None

    # 5. Joint (p, q) selection by BIC
    best_p, best_q = _select_order_bic(y_mod, exog_train, max_ar=MAX_AR, max_dl=MAX_DL)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = _fit_ardl(y_mod, exog_train, best_p, best_q)

    # 6. BG check / bump
    bg_p = _run_bg(model)
    bg_passed = np.isnan(bg_p) or bg_p >= 0.05
    attempts = 0
    while not bg_passed and best_p + 2 <= MAX_AR_BG and attempts < 3:
        best_p += 2
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = _fit_ardl(y_mod, exog_train, best_p, best_q)
            bg_p = _run_bg(model)
            bg_passed = np.isnan(bg_p) or bg_p >= 0.05
        except Exception:
            break
        attempts += 1

    # 7. Forecast
    fc_raw = model.forecast(steps=horizon, exog=exog_future)
    fc_values = np.asarray(fc_raw).reshape(-1)[:horizon]

    if differenced:
        # model is in differences -> integrate back to log levels
        last_level = train_y_log.iloc[-1]
        level_preds = last_level + np.cumsum(fc_values)
        forecast_log = pd.Series(level_preds, index=future_idx, name="y_pred_log")

        # fitted_log[t] = y_log[t-1] + fitted_diff[t]
        fitted_diff = model.fittedvalues
        prev_level = train_y_log.shift(1).reindex(fitted_diff.index)
        fitted_log = (prev_level + fitted_diff).rename("fitted_log")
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
        dl_order=best_q,
        bg_pvalue=bg_p,
        bg_passed=bg_passed,
        fitted_log=fitted_log,
        forecast_log=forecast_log,
        pce_forecast_log=pce_forecast_log,
        exog_cols=list(exog_train.columns) if exog_train is not None else [],
    )
