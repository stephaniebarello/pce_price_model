"""CBO PCE price index projections, chained onto the BEA index level.

The CBO workbook publishes its own PCE price index level plus an annual
percentage change. Only the *growth rates* are used here: they are chained
onto the last actual BEA level so the projected path stays on the BEA base,
then converted to logs for the OLS/ARDL exogenous regressor.

(In practice the two bases nearly coincide — CBO 2025 = 126.906 vs BEA 2025 =
126.919 — but chaining growth keeps the path anchored to BEA regardless.)
"""

from __future__ import annotations

from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd

CBO_FILENAME = "cbo_projections.xlsx"
CBO_SHEET = "data"


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


@lru_cache(maxsize=1)
def load_cbo() -> pd.DataFrame:
    """Return DataFrame with columns [year, level, growth].

    ``growth`` is fractional (0.0262), not percent. Row year Y holds the
    growth from Y-1 to Y.
    """
    path = _project_root() / CBO_FILENAME
    raw = pd.read_excel(path, sheet_name=CBO_SHEET, header=None, skiprows=1)
    raw = raw.iloc[:, :3]
    raw.columns = ["year", "level", "pct_change"]
    raw = raw.dropna(subset=["year", "pct_change"])
    out = pd.DataFrame({
        "year": raw["year"].astype(int),
        "level": pd.to_numeric(raw["level"], errors="coerce"),
        "growth": pd.to_numeric(raw["pct_change"], errors="coerce") / 100.0,
    })
    return out.sort_values("year").reset_index(drop=True)


@lru_cache(maxsize=1)
def cbo_growth() -> pd.Series:
    """Fractional PCE growth rate indexed by year."""
    df = load_cbo()
    return pd.Series(df["growth"].values, index=df["year"].values, name="growth")


def cbo_coverage() -> tuple[int, int]:
    """First and last year for which a CBO growth rate exists."""
    g = cbo_growth()
    return int(g.index.min()), int(g.index.max())


def project_pce_log(
    last_actual_year: int,
    last_actual_log_level: float,
    horizon: int,
) -> pd.Series:
    """Chain CBO growth onto a BEA log level to build a log PCE path.

    log L_t = log L_{t-1} + log(1 + g_t), applied recursively from the anchor.
    Raises ValueError if CBO does not cover every requested year.
    """
    growth = cbo_growth()
    years = [last_actual_year + i + 1 for i in range(horizon)]
    missing = [y for y in years if y not in growth.index]
    if missing:
        lo, hi = cbo_coverage()
        raise ValueError(
            f"CBO projections cover {lo}-{hi}; missing growth rate(s) for {missing}."
        )

    log_level = float(last_actual_log_level)
    path = []
    for y in years:
        log_level = log_level + float(np.log1p(growth.loc[y]))
        path.append(log_level)

    idx = pd.DatetimeIndex([pd.Timestamp(f"{y}-01-01") for y in years])
    return pd.Series(path, index=idx, name="log_pce")


def actual_pce_log_path(pce_log: pd.Series, years: list[int]) -> pd.Series:
    """Slice the actual BEA log PCE series to the requested forecast years.

    Used for the conditional backtest, where the true PCE path is fed to the
    category equations instead of a projection.
    """
    wanted = pd.DatetimeIndex([pd.Timestamp(f"{y}-01-01") for y in years])
    missing = [y for y, ts in zip(years, wanted) if ts not in pce_log.index]
    if missing:
        raise ValueError(f"No actual PCE observation for {missing}.")
    return pd.Series(pce_log.loc[wanted].values, index=wanted, name="log_pce")
