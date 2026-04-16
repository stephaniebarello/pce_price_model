"""Bai-Perron-style structural break detection (ruptures Pelt) and dummy construction."""

from __future__ import annotations

import numpy as np
import pandas as pd

BREAK_CUTOFF = pd.Timestamp("2020-01-01")


def detect_breaks(log_series: pd.Series, penalty_multiplier: float = 2.0) -> list[pd.Timestamp]:
    """Pelt (rbf kernel) with penalty = multiplier * log(n) on log-levels.

    Returns breakpoints as timestamps from the series index.
    """
    import ruptures as rpt

    clean = log_series.dropna()
    signal = clean.values.reshape(-1, 1)
    n = len(signal)
    if n < 8:
        return []
    penalty = penalty_multiplier * np.log(n)
    try:
        algo = rpt.Pelt(model="rbf").fit(signal)
        raw = algo.predict(pen=penalty)
    except Exception:
        return []

    idx = clean.index
    # Pelt returns segment-end indices, last is always n — drop it.
    bp_positions = [p for p in raw if 0 < p < n]
    return [idx[p] for p in bp_positions]


def make_break_dummies(
    index: pd.DatetimeIndex,
    breakpoints: list[pd.Timestamp],
    cutoff: pd.Timestamp = BREAK_CUTOFF,
    late_model: str = "level_only",
    early_model: str = "trend_only",
) -> pd.DataFrame:
    """Construct step (DU) and trend (DT) dummies per break, gated by era.

    Pre-2020 breaks -> trend dummy DT only (user spec).
    Post-2020 breaks -> level dummy DU only.
    """
    dummies: dict[str, pd.Series] = {}
    k = 0
    for bp in breakpoints:
        bp_ts = pd.Timestamp(bp)
        is_late = bp_ts >= cutoff
        if is_late and late_model == "exclude":
            continue
        k += 1
        # Nearest index position
        bp_pos = int(np.argmin(np.abs(index.values - np.datetime64(bp_ts))))
        bp_nearest = index[bp_pos]
        lbl = f"{bp_nearest.year}"
        include_du = (
            (is_late and late_model in ("level_only", "both"))
            or (not is_late and early_model in ("level_only", "both"))
        )
        include_dt = (
            (is_late and late_model == "both")
            or (not is_late and early_model in ("trend_only", "both"))
        )
        if include_du:
            du = pd.Series((index >= bp_nearest).astype(float), index=index, name=f"DU{k}_{lbl}")
            dummies[du.name] = du
        if include_dt:
            dt_vals = np.array([max(0, i - bp_pos) for i in range(len(index))], dtype=float)
            dt = pd.Series(dt_vals, index=index, name=f"DT{k}_{lbl}")
            dummies[dt.name] = dt
    if not dummies:
        return pd.DataFrame(index=index)
    return pd.DataFrame(dummies)
