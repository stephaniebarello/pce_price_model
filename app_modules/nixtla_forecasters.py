"""Thin wrappers for Nixtla forecasters on log-transformed annual PCE series.

Returns a common NixtlaResult dataclass with in-sample fitted, OOS forecast,
and AIC/BIC where available (auto_arima exposes via .model_).
"""

from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np
import pandas as pd


@dataclass
class NixtlaResult:
    model_name: str
    fitted_log: pd.Series          # in-sample fitted values, by ds
    forecast_log: pd.Series        # OOS forecast, by ds
    aic: float | None = None
    bic: float | None = None
    info: dict | None = None


def _to_nixtla_df(log_y: pd.Series, unique_id: str = "1") -> pd.DataFrame:
    return pd.DataFrame({
        "unique_id": unique_id,
        "ds": pd.DatetimeIndex(log_y.index),
        "y": log_y.values.astype(float),
    })


def _forecast_index(last_date: pd.Timestamp, horizon: int) -> pd.DatetimeIndex:
    return pd.DatetimeIndex([pd.Timestamp(f"{last_date.year + i + 1}-01-01") for i in range(horizon)])


def _extract_fitted_from_statsforecast(sf, train_log: pd.Series) -> tuple[pd.Series, float | None, float | None]:
    """Pull fitted values (y - residuals), AIC, BIC from a fit-then-predict sf object."""
    try:
        m = sf.fitted_[0][0].model_
    except Exception:
        return pd.Series(dtype=float, name="fitted_log"), None, None
    if not isinstance(m, dict):
        return pd.Series(dtype=float, name="fitted_log"), None, None
    resid = np.asarray(m.get("residuals") if m.get("residuals") is not None else [])
    fitted_log = pd.Series(dtype=float, name="fitted_log")
    if len(resid) == len(train_log):
        fitted_log = pd.Series(
            train_log.values - resid, index=train_log.index, name="fitted_log"
        )
    aic = float(m["aic"]) if m.get("aic") is not None else None
    bic = float(m["bic"]) if m.get("bic") is not None else None
    return fitted_log, aic, bic


# --- StatsForecast: AutoARIMA ----------------------------------------------
def forecast_auto_arima(train_log: pd.Series, horizon: int) -> NixtlaResult:
    from statsforecast import StatsForecast
    from statsforecast.models import AutoARIMA

    df = _to_nixtla_df(train_log)
    sf = StatsForecast(models=[AutoARIMA(season_length=1, seasonal=False)], freq="YS")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sf.fit(df)
        fc_df = sf.predict(h=horizon)

    pred_col = "AutoARIMA"
    fc_idx = _forecast_index(train_log.index[-1], horizon)
    forecast_log = pd.Series(fc_df[pred_col].values, index=fc_idx, name="y_pred_log")

    fitted_log, aic, bic = _extract_fitted_from_statsforecast(sf, train_log)

    return NixtlaResult(
        model_name="AutoARIMA",
        fitted_log=fitted_log,
        forecast_log=forecast_log,
        aic=aic,
        bic=bic,
    )


# --- StatsForecast: AutoETS ------------------------------------------------
def forecast_auto_ets(train_log: pd.Series, horizon: int) -> NixtlaResult:
    from statsforecast import StatsForecast
    from statsforecast.models import AutoETS

    df = _to_nixtla_df(train_log)
    sf = StatsForecast(models=[AutoETS(season_length=1, model="ZZN")], freq="YS")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sf.fit(df)
        fc_df = sf.predict(h=horizon)

    pred_col = "AutoETS"
    fc_idx = _forecast_index(train_log.index[-1], horizon)
    forecast_log = pd.Series(fc_df[pred_col].values, index=fc_idx, name="y_pred_log")

    fitted_log, aic, bic = _extract_fitted_from_statsforecast(sf, train_log)

    return NixtlaResult(
        model_name="AutoETS",
        fitted_log=fitted_log,
        forecast_log=forecast_log,
        aic=aic,
        bic=bic,
    )


# --- StatsForecast: Dynamic Optimized Theta --------------------------------
def forecast_theta(train_log: pd.Series, horizon: int) -> NixtlaResult:
    from statsforecast import StatsForecast
    from statsforecast.models import DynamicOptimizedTheta

    df = _to_nixtla_df(train_log)
    sf = StatsForecast(models=[DynamicOptimizedTheta(season_length=1)], freq="YS")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sf.fit(df)
        fc_df = sf.predict(h=horizon)

    pred_col = [c for c in fc_df.columns if c not in ("unique_id", "ds")][0]
    fc_idx = _forecast_index(train_log.index[-1], horizon)
    forecast_log = pd.Series(fc_df[pred_col].values, index=fc_idx, name="y_pred_log")

    fitted_log, aic, bic = _extract_fitted_from_statsforecast(sf, train_log)

    return NixtlaResult(
        model_name="Theta",
        fitted_log=fitted_log,
        forecast_log=forecast_log,
        aic=aic,
        bic=bic,
    )


# --- MLForecast: LightGBM --------------------------------------------------
def forecast_lightgbm(train_log: pd.Series, horizon: int) -> NixtlaResult:
    from mlforecast import MLForecast
    from mlforecast.target_transforms import Differences
    import lightgbm as lgb

    df = _to_nixtla_df(train_log)
    mlf = MLForecast(
        models={"lgb": lgb.LGBMRegressor(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=8,
            min_data_in_leaf=3,
            verbosity=-1,
        )},
        freq="YS",
        lags=[1, 2, 3],
        target_transforms=[Differences([1])],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mlf.fit(df, id_col="unique_id", time_col="ds", target_col="y", fitted=True)
        fc_df = mlf.predict(h=horizon)

    fc_idx = _forecast_index(train_log.index[-1], horizon)
    forecast_log = pd.Series(fc_df["lgb"].values, index=fc_idx, name="y_pred_log")

    try:
        ins = mlf.forecast_fitted_values()
        fit_idx = pd.DatetimeIndex(ins["ds"].values)
        fitted_log = pd.Series(ins["lgb"].values, index=fit_idx, name="fitted_log")
    except Exception:
        fitted_log = pd.Series(dtype=float, name="fitted_log")

    return NixtlaResult(
        model_name="LightGBM",
        fitted_log=fitted_log,
        forecast_log=forecast_log,
    )


# --- NeuralForecast: LSTM --------------------------------------------------
LSTM_INPUT_SIZE = 8


def _lstm_insample(nf, train_log: pd.Series, input_size: int) -> pd.Series:
    """One-step-ahead in-sample fit from NeuralForecast.predict_insample.

    predict_insample returns every (cutoff, ds) pair out to h, so it is filtered
    to the h=1 rows to match the one-step-ahead fitted values the other methods
    report. The first ``input_size`` observations are dropped: the LSTM has no
    full input window there, and its warmup predictions are wild enough to
    dominate the in-sample error if kept.
    """
    try:
        ins = nf.predict_insample(step_size=1)
    except Exception:
        return pd.Series(dtype=float, name="fitted_log")

    pred_cols = [c for c in ins.columns if c not in ("unique_id", "ds", "cutoff", "y")]
    if not pred_cols:
        return pd.Series(dtype=float, name="fitted_log")

    ins = ins.copy()
    ins["ds"] = pd.to_datetime(ins["ds"])
    ins["cutoff"] = pd.to_datetime(ins["cutoff"])
    one_step = ins[ins["ds"].dt.year - ins["cutoff"].dt.year == 1]
    if one_step.empty:
        return pd.Series(dtype=float, name="fitted_log")

    fitted = pd.Series(
        one_step[pred_cols[0]].values,
        index=pd.DatetimeIndex(one_step["ds"].values),
        name="fitted_log",
    ).sort_index()

    warmup_end = train_log.index[min(input_size, len(train_log) - 1)]
    return fitted[fitted.index >= warmup_end]


def forecast_lstm(train_log: pd.Series, horizon: int) -> NixtlaResult:
    from neuralforecast import NeuralForecast
    from neuralforecast.models import LSTM

    df = _to_nixtla_df(train_log)
    # Small network, short input given annual data
    model = LSTM(
        h=horizon,
        input_size=LSTM_INPUT_SIZE,
        encoder_hidden_size=32,
        decoder_hidden_size=32,
        max_steps=300,
        learning_rate=1e-3,
        enable_progress_bar=False,
        random_seed=42,
        logger=False,
    )
    nf = NeuralForecast(models=[model], freq="YS")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nf.fit(df)
        fc_df = nf.predict()
        fitted_log = _lstm_insample(nf, train_log, LSTM_INPUT_SIZE)

    pred_col = [c for c in fc_df.columns if c not in ("unique_id", "ds")][0]
    fc_idx = _forecast_index(train_log.index[-1], horizon)
    forecast_log = pd.Series(fc_df[pred_col].values[:horizon], index=fc_idx, name="y_pred_log")

    return NixtlaResult(
        model_name="LSTM",
        fitted_log=fitted_log,
        forecast_log=forecast_log,
        info={"warmup_dropped": LSTM_INPUT_SIZE},
    )
