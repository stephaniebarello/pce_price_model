"""Turn a fitted statsmodels result into a readable specification table.

Both OLS and ARDL carry full inference (standard errors, t-statistics,
p-values, confidence intervals) that the app previously discarded — OLS showed
bare coefficients and ARDL showed none at all. This extracts a compact,
picklable table so it survives session-state caching without holding on to the
statsmodels object.

Raw coefficient names are cryptic (``l1``, ``y_log.L1``, ``DT1_1974.L0``), so
they are rewritten into terms a reader can interpret. When the ARDL equation is
estimated in differences every term is prefixed with delta, because the
coefficients then describe growth rates rather than levels — a distinction that
is easy to misread off an unlabelled table.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

DELTA = "Δ"


def _stars(p: float) -> str:
    if not np.isfinite(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    if p < 0.10:
        return "."
    return ""


def prettify_term(raw: str, differenced: bool = False) -> str:
    """Rewrite a statsmodels coefficient name as an interpretable term."""
    name = str(raw)
    if name in ("const", "Intercept"):
        return "Intercept"

    # statsmodels ARDL suffixes the lag as ".L<k>"; OLS uses bare l1/l2/pce.
    lag = None
    m = re.match(r"^(?P<base>.+)\.L(?P<lag>\d+)$", name)
    if m:
        name = m.group("base")
        lag = int(m.group("lag"))
    elif re.fullmatch(r"l(\d+)", name):
        lag = int(name[1:])
        name = "y_log"
    elif name == "pce":
        name, lag = "log_pce", 0

    d = DELTA if differenced else ""

    bp = re.fullmatch(r"(?P<kind>DU|DT)(?P<k>\d*)_(?P<year>\d{4})", name)
    if bp:
        kind = "Level break" if bp.group("kind") == "DU" else "Trend break"
        label = f"{kind} {bp.group('year')}"
        return f"{d}{label}" if differenced else label

    if name in ("y_log", "y"):
        base = f"{d}log y"
    elif name in ("log_pce", "pce"):
        base = f"{d}log PCE"
    else:
        base = f"{d}{name}"

    if lag is None or lag == 0:
        return f"{base} (t)"
    return f"{base} (t-{lag})"


def coef_table(results, differenced: bool = False) -> pd.DataFrame:
    """Coefficients with inference, as a plain DataFrame."""
    try:
        params = results.params
        bse = results.bse
        tvals = results.tvalues
        pvals = results.pvalues
    except Exception:
        return pd.DataFrame()

    try:
        ci = results.conf_int()
        if isinstance(ci, pd.DataFrame):
            lo, hi = ci.iloc[:, 0], ci.iloc[:, 1]
        else:
            lo, hi = ci[:, 0], ci[:, 1]
    except Exception:
        lo = hi = pd.Series(np.nan, index=params.index)

    rows = []
    for name in params.index:
        p = float(pvals.get(name, np.nan))
        rows.append({
            "Term": prettify_term(name, differenced=differenced),
            "Coefficient": float(params[name]),
            "Std. error": float(bse.get(name, np.nan)),
            "t": float(tvals.get(name, np.nan)),
            "p-value": p,
            "": _stars(p),
            "CI 2.5%": float(lo[name]) if name in getattr(lo, "index", []) else np.nan,
            "CI 97.5%": float(hi[name]) if name in getattr(hi, "index", []) else np.nan,
            "_raw": str(name),
        })
    return pd.DataFrame(rows)


def fit_stats(results) -> dict:
    """Model-level fit statistics.

    R-squared is deliberately omitted: ARDLResults does not expose it, and for a
    differenced equation it would sit on the differenced scale, inviting
    comparisons across specifications that are not valid.
    """
    out: dict = {}
    for key, attr in (("Observations", "nobs"), ("Residual df", "df_resid"),
                      ("AIC", "aic"), ("BIC", "bic"), ("Log-likelihood", "llf")):
        try:
            v = getattr(results, attr, None)
            if v is not None:
                out[key] = float(v)
        except Exception:
            continue
    return out


def summary_text(results) -> str:
    """Raw statsmodels summary, for readers who want the unabridged output."""
    try:
        return str(results.summary())
    except Exception:
        return ""


def significant_terms(table: pd.DataFrame, alpha: float = 0.05) -> list[str]:
    if table.empty or "p-value" not in table:
        return []
    sig = table[(table["p-value"] < alpha) & (table["_raw"] != "const")]
    return sig["Term"].tolist()
