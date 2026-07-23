"""Cross-series summary: how do the methods compare over the whole dataset?

Single-series results are noisy — one category can crown any method. This
aggregates accuracy across many series so the ranking reflects the dataset
rather than one lucky pick.

Two bases are available:
  * "fixed"   — the 2024-25 backtest. Fast, but two observations per series.
  * "rolling" — expanding-origin evaluation per series. Far more reliable and
                correspondingly slower.
"""

from __future__ import annotations

from typing import Callable, Sequence

import itertools
import numpy as np
import pandas as pd

from .data_loader import get_series, split_train_test
from .horse_race import run_method, NAIVE
from .metrics import out_sample_metrics
from .rolling_eval import rolling_evaluate, DEFAULT_MIN_TRAIN
from .series_list import PCE_AGGREGATE

BASIS_FIXED = "fixed"
BASIS_ROLLING = "rolling"


def evaluate_series_set(
    series_names: Sequence[str],
    pce_log: pd.Series,
    methods: Sequence[str],
    basis: str = BASIS_FIXED,
    train_end_year: int = 2023,
    horizon: int = 2,
    min_train: int = DEFAULT_MIN_TRAIN,
    progress_cb: Callable[[float, str], None] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score every method on every series.

    Returns (per_series_rmse, raw_errors):
      per_series_rmse — index = series, columns = methods, values = RMSE
      raw_errors      — long frame of individual errors (empty for "fixed")
    """
    rows: list[dict] = []
    raw: list[pd.DataFrame] = []
    total = max(len(series_names), 1)

    for k, name in enumerate(series_names):
        is_pce = name == PCE_AGGREGATE
        try:
            sdf = get_series(name).set_index("ds")
        except Exception:
            continue
        y = sdf["y_log"]

        if basis == BASIS_ROLLING:
            try:
                d = rolling_evaluate(
                    y_log=y, pce_log=pce_log, horizon=horizon,
                    min_train=min_train, methods=methods, is_pce_series=is_pce,
                )
            except Exception:
                d = pd.DataFrame()
            if not d.empty:
                d = d.copy()
                d["series"] = name
                raw.append(d)
                for m, g in d.groupby("method"):
                    rows.append({"series": name, "method": m,
                                 "rmse": float(np.sqrt((g["error"] ** 2).mean()))})
        else:
            tr, te = split_train_test(y.reset_index(), train_end_year=train_end_year)
            tr = tr.set_index("ds")["y_log"]
            te = te.set_index("ds")["y_log"]
            if len(te) < horizon:
                continue
            train_pce = pce_log.reindex(tr.index)
            future_pce = None if is_pce else pce_log.reindex(te.index[:horizon])
            for m in methods:
                try:
                    out = run_method(m, tr, train_pce, horizon,
                                     future_pce_log=future_pce, is_pce_series=is_pce)
                    r = out_sample_metrics(te, out.forecast_log)["oos_rmse"]
                except Exception:
                    continue
                if np.isfinite(r):
                    rows.append({"series": name, "method": m, "rmse": float(r)})

        if progress_cb is not None:
            progress_cb((k + 1) / total, name)

    if not rows:
        return pd.DataFrame(), pd.DataFrame()

    per = (pd.DataFrame(rows)
           .pivot(index="series", columns="method", values="rmse"))
    per = per[[m for m in methods if m in per.columns]]
    raw_df = pd.concat(raw, ignore_index=True) if raw else pd.DataFrame()
    return per, raw_df


def summary_table(per: pd.DataFrame) -> pd.DataFrame:
    """Median / mean RMSE across series, plus how often each method wins."""
    if per.empty:
        return pd.DataFrame()
    best = per.idxmin(axis=1)
    wins = best.value_counts()
    rows = []
    for m in per.columns:
        col = per[m].dropna()
        rows.append({
            "Method": m,
            "Median RMSE": col.median(),
            "Mean RMSE": col.mean(),
            "Best on N series": int(wins.get(m, 0)),
            "Series scored": int(len(col)),
        })
    return (pd.DataFrame(rows)
            .sort_values("Median RMSE")
            .reset_index(drop=True))


def head_to_head(per: pd.DataFrame) -> pd.DataFrame:
    """Square matrix: share of series where the ROW method beats the COLUMN method."""
    if per.empty:
        return pd.DataFrame()
    cols = list(per.columns)
    out = pd.DataFrame(index=cols, columns=cols, dtype=float)
    for a, b in itertools.product(cols, cols):
        if a == b:
            out.loc[a, b] = np.nan
            continue
        d = per[[a, b]].dropna()
        out.loc[a, b] = 100.0 * (d[a] < d[b]).sum() / len(d) if len(d) else np.nan
    return out


def pair_records(per: pd.DataFrame, pairs: Sequence[tuple[str, str]]) -> pd.DataFrame:
    """Explicit win/loss records for the match-ups worth calling out."""
    if per.empty:
        return pd.DataFrame()
    rows = []
    for a, b in pairs:
        if a not in per.columns or b not in per.columns:
            continue
        d = per[[a, b]].dropna()
        if not len(d):
            continue
        w = int((d[a] < d[b]).sum())
        rows.append({
            "Match-up": f"{a} vs {b}",
            "Wins": w,
            "Losses": len(d) - w,
            "Win rate %": 100.0 * w / len(d),
            f"Median RMSE (first)": d[a].median(),
            f"Median RMSE (second)": d[b].median(),
        })
    return pd.DataFrame(rows)


def vs_benchmark(per: pd.DataFrame, benchmark: str = NAIVE) -> pd.DataFrame:
    """Every method's record against the naive benchmark."""
    if per.empty or benchmark not in per.columns:
        return pd.DataFrame()
    rows = []
    for m in per.columns:
        if m == benchmark:
            continue
        d = per[[m, benchmark]].dropna()
        if not len(d):
            continue
        w = int((d[m] < d[benchmark]).sum())
        rows.append({
            "Method": m,
            "Beats naive on": w,
            "Of series": len(d),
            "Win rate %": 100.0 * w / len(d),
            "Median RMSE": d[m].median(),
            "Naive median": d[benchmark].median(),
        })
    return (pd.DataFrame(rows)
            .sort_values("Win rate %", ascending=False)
            .reset_index(drop=True))


def era_table(raw: pd.DataFrame, methods: Sequence[str], shock_start: int = 2020) -> pd.DataFrame:
    """Pooled RMSE by regime — only available on the rolling basis."""
    if raw.empty:
        return pd.DataFrame()
    d = raw.copy()
    calm, shock = f"Calm (pre-{shock_start})", f"Shock ({shock_start}+)"
    d["era"] = np.where(d["target"] >= shock_start, shock, calm)
    rows = []
    for m in methods:
        g = d[d["method"] == m]
        if g.empty:
            continue
        row = {"Method": m}
        for era in (calm, shock):
            ge = g[g["era"] == era]
            row[era] = float(np.sqrt((ge["error"] ** 2).mean())) if len(ge) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)
