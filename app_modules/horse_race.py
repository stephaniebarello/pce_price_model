"""Orchestrator: run any subset of the 7 methods on a single series and collect results."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .naive_forecaster import forecast_naive, NaiveResult
from .ols_forecaster import forecast_ols, OLSResult
from .ardl_forecaster import forecast_ardl, ARDLResult
from .nixtla_forecasters import (
    forecast_auto_arima,
    forecast_auto_ets,
    forecast_theta,
    forecast_lightgbm,
    forecast_lstm,
    NixtlaResult,
)
from .metrics import in_sample_metrics, out_sample_metrics
from .model_spec import coef_table, fit_stats, summary_text

NAIVE = "Naive RW+drift"

# Benchmark first: everything after it has to justify its complexity.
METHODS = [NAIVE, "OLS", "ARDL", "AutoARIMA", "AutoETS", "Theta", "LightGBM", "LSTM"]


@dataclass
class ModelOutput:
    method: str
    fitted_log: pd.Series
    forecast_log: pd.Series
    aic: float | None
    bic: float | None
    metadata: dict                     # method-specific extras (diagnostics, etc.)


def run_method(
    method: str,
    train_y_log: pd.Series,
    train_pce_log: pd.Series,
    horizon: int,
    future_pce_log: pd.Series | None = None,
    is_pce_series: bool = False,
) -> ModelOutput:
    """Dispatch to the chosen forecaster and normalize output."""
    if method == NAIVE:
        res_nv: NaiveResult = forecast_naive(train_y_log, horizon)
        return ModelOutput(
            method=NAIVE,
            fitted_log=res_nv.fitted_log,
            forecast_log=res_nv.forecast_log,
            aic=res_nv.aic, bic=res_nv.bic,
            metadata={
                "spec": "log y_t = log y_{t-1} + mu",
                "drift": res_nv.drift,
                "drift_pct": 100.0 * (np.exp(res_nv.drift) - 1.0),
                "sigma": res_nv.sigma,
            },
        )

    if method == "OLS":
        if is_pce_series:
            # OLS on PCE itself = the AR(2) equation
            from .ols_forecaster import _fit_ar2_ols, _forecast_ar2
            model = _fit_ar2_ols(train_y_log)
            hist = train_y_log.dropna().values.tolist()
            fc_values = _forecast_ar2(model, hist, horizon)
            last_year = train_y_log.index[-1].year
            fc_idx = pd.DatetimeIndex([pd.Timestamp(f"{last_year + i + 1}-01-01") for i in range(horizon)])
            forecast_log = pd.Series(fc_values, index=fc_idx, name="y_pred_log")
            fitted_log = pd.Series(model.fittedvalues.values, index=model.fittedvalues.index)
            return ModelOutput(
                method="OLS",
                fitted_log=fitted_log,
                forecast_log=forecast_log,
                aic=float(model.aic), bic=float(model.bic),
                metadata={
                    "spec": "AR(2)",
                    "params": model.params.to_dict(),
                    "coef_table": coef_table(model),
                    "fit_stats": fit_stats(model),
                    "summary_text": summary_text(model),
                },
            )
        res: OLSResult = forecast_ols(train_y_log, train_pce_log, horizon, future_pce_log=future_pce_log)
        return ModelOutput(
            method="OLS",
            fitted_log=res.fitted_log,
            forecast_log=res.forecast_log,
            aic=float(res.model.aic), bic=float(res.model.bic),
            metadata={
                "spec": "log y = log y_{t-1} + log y_{t-2} + log pce_t",
                "params": res.model.params.to_dict(),
                "coef_table": coef_table(res.model),
                "fit_stats": fit_stats(res.model),
                "summary_text": summary_text(res.model),
                "pce_forecast_log": res.pce_forecast_log,
            },
        )

    if method == "ARDL":
        res_a: ARDLResult = forecast_ardl(
            train_y_log, train_pce_log, horizon,
            future_pce_log=future_pce_log, is_pce_series=is_pce_series,
        )
        return ModelOutput(
            method="ARDL",
            fitted_log=res_a.fitted_log,
            forecast_log=res_a.forecast_log,
            aic=float(res_a.model.aic), bic=float(res_a.model.bic),
            metadata={
                "verdict": res_a.stationarity.verdict,
                "adf_p": res_a.stationarity.adf_pvalue,
                "kpss_p": res_a.stationarity.kpss_pvalue,
                "ls_stat": res_a.stationarity.ls_stat,
                "differenced": res_a.differenced,
                "breakpoints": [str(b.date()) for b in res_a.breakpoints],
                "ls_breakpoints": [str(pd.Timestamp(b).date()) for b in res_a.stationarity.ls_breakpoints],
                "chosen_lags": res_a.chosen_lags,
                "dl_order": res_a.dl_order,
                "bg_pvalue": res_a.bg_pvalue,
                "bg_passed": res_a.bg_passed,
                "exog_cols": res_a.exog_cols,
                "pce_forecast_log": res_a.pce_forecast_log,
                "coef_table": coef_table(res_a.model, differenced=res_a.differenced),
                "fit_stats": fit_stats(res_a.model),
                "summary_text": summary_text(res_a.model),
            },
        )

    if method in ("AutoARIMA", "AutoETS", "Theta", "LightGBM", "LSTM"):
        fn = {
            "AutoARIMA": forecast_auto_arima,
            "AutoETS": forecast_auto_ets,
            "Theta": forecast_theta,
            "LightGBM": forecast_lightgbm,
            "LSTM": forecast_lstm,
        }[method]
        res_n: NixtlaResult = fn(train_y_log, horizon)
        return ModelOutput(
            method=method,
            fitted_log=res_n.fitted_log,
            forecast_log=res_n.forecast_log,
            aic=res_n.aic, bic=res_n.bic,
            metadata={},
        )

    raise ValueError(f"Unknown method: {method}")


def build_metrics_table(
    outputs: list[ModelOutput],
    train_y_log: pd.Series,
    test_y_log: pd.Series,
) -> pd.DataFrame:
    rows = []
    for out in outputs:
        ism = in_sample_metrics(train_y_log, out.fitted_log)
        osm = out_sample_metrics(test_y_log, out.forecast_log)
        rows.append({
            "Method": out.method,
            "IS MAE": ism["is_mae"],
            "IS RMSE": ism["is_rmse"],
            "AIC": out.aic if out.aic is not None else np.nan,
            "BIC": out.bic if out.bic is not None else np.nan,
            "OOS MAE": osm["oos_mae"],
            "OOS RMSE": osm["oos_rmse"],
        })
    df = pd.DataFrame(rows)
    return df


def run_horse_race(
    train_y_log: pd.Series,
    train_pce_log: pd.Series,
    test_y_log: pd.Series,
    horizon: int,
    methods: list[str] = None,
    is_pce_series: bool = False,
    future_pce_log: pd.Series | None = None,
) -> tuple[list[ModelOutput], pd.DataFrame]:
    """Run all (or a subset of) methods and return outputs + metrics table."""
    methods = methods or METHODS
    outputs = []
    for m in methods:
        try:
            out = run_method(m, train_y_log, train_pce_log, horizon,
                             future_pce_log=future_pce_log, is_pce_series=is_pce_series)
            outputs.append(out)
        except Exception as e:
            # Log a sentinel output to keep the table aligned
            outputs.append(ModelOutput(
                method=m,
                fitted_log=pd.Series(dtype=float),
                forecast_log=pd.Series(dtype=float),
                aic=None, bic=None,
                metadata={"error": str(e)},
            ))
    table = build_metrics_table(outputs, train_y_log, test_y_log)
    return outputs, table
