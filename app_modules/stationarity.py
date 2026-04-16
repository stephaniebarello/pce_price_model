"""Stationarity testing (ADF, KPSS, Lee-Strazicich) and combined verdict."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import warnings

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tools.sm_exceptions import InterpolationWarning

warnings.simplefilter("ignore", InterpolationWarning)


# --- Lee-Strazicich critical-value lookup (Model C, 2 breaks) --------------
_LS_LAMBDA = np.array([0.2, 0.4, 0.6, 0.8])
_LS_CV = {
    "1%": np.array([[-6.16, -6.41, -6.33, -6.20], [-6.41, -6.45, -6.42, -6.32],
                    [-6.33, -6.42, -6.32, -6.16], [-6.20, -6.32, -6.16, -5.98]]),
    "5%": np.array([[-5.59, -5.74, -5.75, -5.67], [-5.74, -5.67, -5.73, -5.67],
                    [-5.75, -5.73, -5.59, -5.65], [-5.67, -5.67, -5.65, -5.59]]),
    "10%": np.array([[-5.27, -5.37, -5.44, -5.34], [-5.37, -5.30, -5.40, -5.34],
                     [-5.44, -5.40, -5.27, -5.31], [-5.34, -5.34, -5.31, -5.27]]),
}


def _get_ls_cv(lam1: float, lam2: float, level: str = "5%") -> float:
    interp = RegularGridInterpolator(
        (_LS_LAMBDA, _LS_LAMBDA), _LS_CV[level],
        method="linear", bounds_error=False, fill_value=None,
    )
    return float(interp([[np.clip(lam1, 0.2, 0.8), np.clip(lam2, 0.2, 0.8)]]))


def lee_strazicich_test(
    series: pd.Series,
    breaks: int = 2,
    trim: float = 0.10,
    max_lags: int = 4,
    criterion: str = "AIC",
) -> dict:
    """Lee-Strazicich (2003) Model C minimum-LM unit root test with 2 breaks.

    Null: unit root with breaks. Alt: trend-stationary with breaks.
    """
    clean = series.replace([np.inf, -np.inf], np.nan).dropna()
    y = clean.values.astype(float)
    n = len(y)
    k_schwert = min(int(np.floor(12.0 * (n / 100.0) ** 0.25)), max_lags)
    trim_n = max(int(np.floor(trim * n)), 3)
    search = list(range(trim_n, n - trim_n))
    if len(search) < 2:
        raise ValueError(f"Series too short for LS test (n={n})")

    def build_Z(bps):
        t = np.arange(1, n + 1, dtype=float)
        cols = [np.ones(n), t]
        for bp in bps:
            cols.append((t > bp).astype(float))
            cols.append(np.where(t > bp, t - bp, 0.0))
        return np.column_stack(cols)

    def build_dZ_reduced(bps):
        return np.diff(build_Z(bps), axis=0)[:, 1:]

    def ols(X, yv):
        b = np.linalg.lstsq(X, yv, rcond=None)[0]
        return b, yv - X @ b

    def compute_tau(bps, k):
        _, e = ols(build_Z(bps), y)
        S = np.cumsum(e)
        dS = np.diff(S)
        dZ_red = build_dZ_reduced(bps)
        start, end = k, len(dS)
        nobs = end - start
        nreg = 1 + dZ_red.shape[1] + k
        if nobs <= nreg + 2:
            return np.nan
        parts = [S[start:end, None], dZ_red[start:end]]
        if k > 0:
            parts.append(np.column_stack([dS[start - j:end - j] for j in range(1, k + 1)]))
        X = np.column_stack(parts)
        ydep = dS[start:end]
        if np.linalg.matrix_rank(X) < X.shape[1]:
            return np.nan
        b, resid = ols(X, ydep)
        sse = float(resid @ resid)
        if sse <= 0:
            return np.nan
        sigma2 = sse / (nobs - nreg)
        var_b0 = sigma2 * np.linalg.pinv(X.T @ X)[0, 0]
        if var_b0 <= 0:
            return np.nan
        return float(b[0] / np.sqrt(var_b0))

    def select_lag(bps):
        _, e = ols(build_Z(bps), y)
        S = np.cumsum(e)
        dS = np.diff(S)
        dZ_red = build_dZ_reduced(bps)
        best_ic, best_k = np.inf, 0
        for k in range(max_lags + 1):
            start, end = k, len(dS)
            nobs = end - start
            nreg = 1 + dZ_red.shape[1] + k
            if nobs <= nreg + 2:
                break
            parts = [S[start:end, None], dZ_red[start:end]]
            if k > 0:
                parts.append(np.column_stack([dS[start - j:end - j] for j in range(1, k + 1)]))
            X = np.column_stack(parts)
            ydep = dS[start:end]
            if np.linalg.matrix_rank(X) < X.shape[1]:
                continue
            _, resid = ols(X, ydep)
            sse = float(resid @ resid)
            if sse <= 0:
                continue
            ll = -nobs / 2.0 * np.log(sse / nobs)
            penalty = (2 if criterion == "AIC" else np.log(nobs)) * nreg
            ic = -2 * ll + penalty
            if ic < best_ic:
                best_ic, best_k = ic, k
        return best_k

    candidates = (
        [(bp,) for bp in search] if breaks == 1
        else [(b1, b2) for b1, b2 in combinations(search, 2) if b2 - b1 >= trim_n]
    )
    best_stat, best_bps = np.inf, None
    for bps in candidates:
        tau = compute_tau(bps, k_schwert)
        if np.isfinite(tau) and tau < best_stat:
            best_stat, best_bps = tau, bps
    if best_bps is None:
        raise ValueError(f"No finite LS statistic found (n={n})")

    optimal_k = select_lag(best_bps)
    best_stat = compute_tau(best_bps, optimal_k)

    lam1 = best_bps[0] / n
    lam2 = best_bps[1] / n if len(best_bps) > 1 else lam1
    cv = {lvl: _get_ls_cv(lam1, lam2, lvl) for lvl in ("1%", "5%", "10%")}
    cv_5pct = cv["5%"]
    idx = clean.index

    return {
        "test_stat": best_stat,
        "critical_values": cv,
        "cv_5pct": cv_5pct,
        "breakpoints": [idx[bp] for bp in best_bps],
        "break_indices": list(best_bps),
        "break_fractions": [bp / n for bp in best_bps],
        "optimal_lags": optimal_k,
        "is_stationary": best_stat < cv_5pct,
    }


@dataclass
class StationarityVerdict:
    adf_pvalue: float
    adf_stationary: bool  # True if ADF rejects unit root at 5%
    kpss_pvalue: float
    kpss_stationary: bool  # True if KPSS fails to reject stationarity at 5%
    ls_stat: float
    ls_cv_5pct: float
    ls_stationary: bool
    ls_breakpoints: list
    verdict: str  # 'stationary' | 'stationary_with_breaks' | 'non_stationary'
    reason: str


def test_stationarity(log_series: pd.Series) -> StationarityVerdict:
    """Run ADF, KPSS, and LS and return a combined verdict.

    Conflict rule: LS is primary. If LS says stationary, accept (with breaks if any).
    If LS says non-stationary but BOTH ADF rejects unit root AND KPSS fails to reject
    stationarity, treat as stationary (no breaks). Otherwise non-stationary.
    """
    y = log_series.dropna()

    # ADF: null is unit root. reject (p < 0.05) => stationary.
    adf_res = adfuller(y.values, autolag="AIC")
    adf_p = float(adf_res[1])
    adf_stationary = adf_p < 0.05

    # KPSS: null is stationarity. fail-to-reject (p >= 0.05) => stationary.
    kpss_res = kpss(y.values, regression="c", nlags="auto")
    kpss_p = float(kpss_res[1])
    kpss_stationary = kpss_p >= 0.05

    # Lee-Strazicich
    try:
        ls = lee_strazicich_test(y, breaks=2, trim=0.10, max_lags=4)
        ls_stat = ls["test_stat"]
        ls_cv = ls["cv_5pct"]
        ls_stat_flag = ls["is_stationary"]
        ls_bps = ls["breakpoints"]
    except Exception:
        ls_stat = np.nan
        ls_cv = np.nan
        ls_stat_flag = False
        ls_bps = []

    if ls_stat_flag:
        verdict = "stationary_with_breaks" if ls_bps else "stationary"
        reason = "LS rejects unit root at 5%."
    elif adf_stationary and kpss_stationary:
        verdict = "stationary"
        reason = "LS non-stationary but ADF and KPSS both indicate stationarity."
    else:
        verdict = "non_stationary"
        reason = "LS non-stationary and ADF/KPSS do not jointly confirm stationarity."

    return StationarityVerdict(
        adf_pvalue=adf_p,
        adf_stationary=adf_stationary,
        kpss_pvalue=kpss_p,
        kpss_stationary=kpss_stationary,
        ls_stat=ls_stat,
        ls_cv_5pct=ls_cv,
        ls_stationary=ls_stat_flag,
        ls_breakpoints=ls_bps,
        verdict=verdict,
        reason=reason,
    )
