"""Load BEA PCE Fisher Price Index data from the provided annual CSV."""

from __future__ import annotations

from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd

from .series_list import ALLOWED_SERIES, PCE_AGGREGATE

CSV_FILENAME = "bea_table_2_4_4U_annual.csv"


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


@lru_cache(maxsize=1)
def load_raw() -> pd.DataFrame:
    path = _project_root() / CSV_FILENAME
    df = pd.read_csv(path)
    df = df[(df["Metric"] == "Fisher Price Index") & (df["Unit"] == "Level")].copy()
    df["Period"] = df["Period"].astype(int)
    df["Value"] = pd.to_numeric(df["Value"], errors="coerce")
    df["ds"] = pd.to_datetime(df["Period"].astype(str) + "-01-01")
    return df


def available_series() -> list[str]:
    raw = load_raw()
    present = set(raw["Series"].unique())
    return [s for s in ALLOWED_SERIES if s in present]


def get_series(name: str) -> pd.DataFrame:
    """Return DataFrame with columns [ds, y, y_log] for the named series."""
    raw = load_raw()
    sub = raw[raw["Series"] == name][["ds", "Value"]].sort_values("ds").reset_index(drop=True)
    if sub.empty:
        raise ValueError(f"Series not found: {name!r}")
    out = pd.DataFrame({
        "ds": sub["ds"],
        "y": sub["Value"].astype(float),
    })
    out["y_log"] = np.log(out["y"])
    return out


def get_pce() -> pd.DataFrame:
    return get_series(PCE_AGGREGATE)


def split_train_test(df: pd.DataFrame, train_end_year: int = 2023) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = df[df["ds"].dt.year <= train_end_year].reset_index(drop=True)
    test = df[df["ds"].dt.year > train_end_year].reset_index(drop=True)
    return train, test
