"""Expanding-window (rolling-origin) out-of-sample evaluation.

The fixed 2024-25 backtest scores every method on TWO observations, which is
far too thin to rank eight methods: on New motor vehicles a single origin makes
AutoARIMA look 3x better than a random walk, while 31 origins put it 13% ahead.

This module replays history instead. For each origin year T from
``min_train`` onward it fits on 1959..T, forecasts T+1..T+h, and scores against
what actually happened. The training window EXPANDS (1959..T always starts at
1959) rather than sliding, because 65 annual observations are too few to
discard early history, and the ARDL already absorbs structural change through
its break dummies.

Caveats that belong in any writeup:
  * Pseudo out-of-sample. The BEA CSV is the current vintage, so each origin
    sees revised data it could not have had in real time. A true real-time
    backtest needs data vintages.
  * OLS/ARDL stay CONDITIONAL: they receive actual PCE over the forecast
    window at every origin, exactly as in the fixed backtest.
  * Skill at h=1..2 says little about the 10-year projection.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import pandas as pd

from .horse_race import run_method, METHODS, NAIVE

DEFAULT_MIN_TRAIN = 35     # ARDL fits ~10 parameters; fewer obs are unreliable
SHOCK_START = 2020         # boundary for the calm / inflation-shock split
SLOW_METHODS = ("LightGBM",)


def default_methods(include_slow: bool = False) -> list[str]:
    return [m for m in METHODS if include_slow or m not in SLOW_METHODS]


def n_origins(n_obs: int, horizon: int, min_train: int) -> int:
    """How many origins an expanding-window run would produce."""
    return max(0, n_obs - horizon - min_train + 1)


def rolling_evaluate(
    y_log: pd.Series,
    pce_log: pd.Series,
    horizon: int = 2,
    min_train: int = DEFAULT_MIN_TRAIN,
    methods: Sequence[str] | None = None,
    is_pce_series: bool = False,
    progress_cb: Callable[[float, str], None] | None = None,
    errors_out: dict | None = None,
) -> pd.DataFrame:
    """Run the expanding-window evaluation.

    Returns one row per (origin, target year, horizon step, method) with the
    forecast, the actual, and the error in log space.

    ``errors_out``, if given, is populated as {method: (n_failed, last_message)}.
    A method that raises at every origin would otherwise vanish from the results
    with no indication that anything went wrong — which is exactly what happened
    when the statsforecast methods failed in a deployment but not locally.
    """
    methods = list(methods) if methods is not None else default_methods()
    y = y_log.dropna()
    n = len(y)
    total = n_origins(n, horizon, min_train)
    if total <= 0:
        raise ValueError(
            f"Series has {n} observations; an expanding-window run with "
            f"min_train={min_train} and h={horizon} needs at least "
            f"{min_train + horizon}."
        )

    records: list[dict] = []
    for step, i in enumerate(range(min_train, n - horizon + 1)):
        train_y = y.iloc[:i]
        target_idx = y.index[i:i + horizon]
        actual = y.iloc[i:i + horizon]

        # Align PCE by DATE, not position: some categories start after 1959.
        train_pce = pce_log.reindex(train_y.index)
        future_pce = None if is_pce_series else pce_log.reindex(target_idx)

        origin_year = int(train_y.index[-1].year)
        for m in methods:
            try:
                out = run_method(
                    m, train_y, train_pce, horizon,
                    future_pce_log=future_pce, is_pce_series=is_pce_series,
                )
            except Exception as e:
                if errors_out is not None:
                    n, _ = errors_out.get(m, (0, ""))
                    errors_out[m] = (n + 1, f"{type(e).__name__}: {e}")
                continue
            fc = out.forecast_log
            if len(fc) < horizon:
                if errors_out is not None:
                    n, _ = errors_out.get(m, (0, ""))
                    errors_out[m] = (n + 1, f"returned {len(fc)} of {horizon} forecast steps")
                continue
            for h in range(horizon):
                pred = float(fc.iloc[h])
                act = float(actual.iloc[h])
                if not np.isfinite(pred):
                    continue
                records.append({
                    "origin": origin_year,
                    "target": int(pd.Timestamp(target_idx[h]).year),
                    "h": h + 1,
                    "method": m,
                    "forecast": pred,
                    "actual": act,
                    "error": pred - act,
                })

        if progress_cb is not None:
            progress_cb((step + 1) / total, f"origin {origin_year}")

    return pd.DataFrame(records)


# --- aggregation -----------------------------------------------------------
def _rmse(g: pd.DataFrame) -> float:
    return float(np.sqrt((g["error"] ** 2).mean()))


def _mae(g: pd.DataFrame) -> float:
    return float(g["error"].abs().mean())


def summarize(df: pd.DataFrame, methods: Sequence[str]) -> pd.DataFrame:
    """Pooled RMSE/MAE plus per-horizon RMSE, one row per method."""
    if df.empty:
        return pd.DataFrame()
    rows = []
    for m in methods:
        g = df[df["method"] == m]
        if g.empty:
            continue
        row = {"Method": m, "RMSE": _rmse(g), "MAE": _mae(g), "n": len(g)}
        for h, gh in g.groupby("h"):
            row[f"RMSE h={h}"] = _rmse(gh)
        rows.append(row)
    out = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    return out


def summarize_by_era(df: pd.DataFrame, methods: Sequence[str],
                     shock_start: int = SHOCK_START) -> pd.DataFrame:
    """RMSE split into the calm period and the inflation shock.

    Kept separate because the ranking inverts: sophisticated methods beat the
    naive benchmark comfortably in calm years and lose much of that edge once
    the 2020+ shock is included.
    """
    if df.empty:
        return pd.DataFrame()
    d = df.copy()
    calm = f"Calm (pre-{shock_start})"
    shock = f"Shock ({shock_start}+)"
    d["era"] = np.where(d["target"] >= shock_start, shock, calm)
    rows = []
    for m in methods:
        g = d[d["method"] == m]
        if g.empty:
            continue
        row = {"Method": m}
        for era in (calm, shock):
            ge = g[g["era"] == era]
            row[era] = _rmse(ge) if len(ge) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def beats_benchmark(summary: pd.DataFrame) -> tuple[list[str], list[str], float]:
    """Split methods into those that beat the naive benchmark and those that don't."""
    if summary.empty or NAIVE not in set(summary["Method"]):
        return [], [], float("nan")
    bench = float(summary.loc[summary["Method"] == NAIVE, "RMSE"].iloc[0])
    others = summary[summary["Method"] != NAIVE]
    beat = others.loc[others["RMSE"] < bench, "Method"].tolist()
    lost = others.loc[others["RMSE"] >= bench, "Method"].tolist()
    return beat, lost, bench
