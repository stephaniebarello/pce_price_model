"""Streamlit app: BEA PCE Fisher Price Index forecasting.

Two modes:
1. Single Model: fit one of seven methods on a chosen series, show fit/forecast + diagnostics.
2. Horse Race: fit all seven methods, compare OOS performance.

Both modes also render a 10-year TRUE forecast (refit on the full 1959-2025 sample,
project to 2035).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from app_modules.data_loader import (
    available_series,
    get_series,
    get_pce,
    split_train_test,
)
from app_modules.series_list import PCE_AGGREGATE
from app_modules.horse_race import (
    METHODS,
    run_method,
    run_horse_race,
    build_metrics_table,
    ModelOutput,
)
from app_modules.plots import (
    plot_single_forecast,
    plot_horse_race,
    plot_long_forecast,
)


TRAIN_END_YEAR = 2023
TEST_HORIZON = 2
LONG_HORIZON = 10


st.set_page_config(
    page_title="BEA PCE Price Index Forecasting",
    layout="wide",
)

st.title("BEA PCE Fisher Price Index — Forecasting Horse Race")
st.caption(
    "USU class project · Annual data, 1959–2025 · Train ≤ 2023 · Test 2024–2025 · "
    "All charts in log space."
)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Configuration")
    mode = st.radio(
        "Mode",
        options=["Single Model", "Horse Race"],
        help="Single Model fits one method. Horse Race fits all 7 and compares.",
    )

    series_options = available_series()
    default_idx = series_options.index("New motor vehicles (55)") if "New motor vehicles (55)" in series_options else 0
    series_name = st.selectbox("Series", options=series_options, index=default_idx)

    if mode == "Single Model":
        method = st.selectbox("Method", options=METHODS, index=0)
    else:
        method = None

    st.markdown("---")
    st.caption(
        f"**Fixed split:** train ≤ {TRAIN_END_YEAR} · test {TRAIN_END_YEAR + 1}–{TRAIN_END_YEAR + TEST_HORIZON} (h={TEST_HORIZON})."
    )
    st.caption(f"**10-year projection:** refit on full sample, forecast h={LONG_HORIZON}.")

    run_clicked = st.button("Run", type="primary", use_container_width=True)


# ---------------------------------------------------------------------------
# Load series
# ---------------------------------------------------------------------------
try:
    series_df = get_series(series_name).set_index("ds")
except Exception as e:
    st.error(f"Could not load series '{series_name}': {e}")
    st.stop()

pce_df = get_pce().set_index("ds")

is_pce = series_name == PCE_AGGREGATE

# Split
train_df, test_df = split_train_test(series_df.reset_index(), train_end_year=TRAIN_END_YEAR)
train_df = train_df.set_index("ds")
test_df = test_df.set_index("ds")

pce_train, pce_test = split_train_test(pce_df.reset_index(), train_end_year=TRAIN_END_YEAR)
pce_train = pce_train.set_index("ds")
pce_test = pce_test.set_index("ds")

train_y_log = train_df["y_log"]
test_y_log = test_df["y_log"]
train_pce_log = pce_train["y_log"]
full_y_log = series_df["y_log"]
full_pce_log = pce_df["y_log"]


# ---------------------------------------------------------------------------
# Series summary
# ---------------------------------------------------------------------------
col_a, col_b, col_c, col_d = st.columns(4)
col_a.metric("Observations", f"{len(series_df)}")
col_a.caption(f"{series_df.index.year.min()}–{series_df.index.year.max()}")
col_b.metric("Train / Test", f"{len(train_df)} / {len(test_df)}")
col_c.metric("Latest level", f"{series_df['y'].iloc[-1]:.2f}")
if len(series_df) > 1:
    last_growth = 100 * (series_df["y"].iloc[-1] / series_df["y"].iloc[-2] - 1)
    col_d.metric("YoY (latest)", f"{last_growth:+.2f}%")

st.markdown("---")


# ---------------------------------------------------------------------------
# Helpers for rendering
# ---------------------------------------------------------------------------
def _render_single_diagnostics(out: ModelOutput):
    md = out.metadata or {}
    if out.method == "OLS":
        with st.expander("OLS diagnostics", expanded=True):
            st.write(f"**Spec:** `{md.get('spec', '')}`")
            params = md.get("params", {})
            if params:
                st.write("**Coefficients**")
                st.dataframe(
                    pd.DataFrame({"coef": params}).round(4),
                    use_container_width=True,
                )
    elif out.method == "ARDL":
        with st.expander("ARDL diagnostics", expanded=True):
            st.write(f"**Stationarity verdict:** `{md.get('verdict', '?')}`")
            st.write(
                f"ADF p = {md.get('adf_p'):.4f}, "
                f"KPSS p = {md.get('kpss_p'):.4f}, "
                f"LS stat = {md.get('ls_stat'):.4f}"
            )
            st.write(f"**Differenced:** {md.get('differenced')}")
            bps = md.get("breakpoints", [])
            st.write(f"**Breakpoints:** {bps if bps else 'none detected'}")
            st.write(f"**Chosen ARDL lag (p):** {md.get('chosen_lags')}")
            bg_p = md.get("bg_pvalue")
            if bg_p is not None and not (isinstance(bg_p, float) and np.isnan(bg_p)):
                st.write(
                    f"**Breusch-Godfrey p:** {bg_p:.4f} → "
                    f"{'pass' if md.get('bg_passed') else 'fail'}"
                )
            exog_cols = md.get("exog_cols", [])
            if exog_cols:
                st.write(f"**Exogenous regressors:** `{', '.join(exog_cols)}`")
    else:
        with st.expander(f"{out.method} diagnostics", expanded=False):
            aic = out.aic
            bic = out.bic
            st.write(f"AIC: {aic:.3f}" if aic is not None else "AIC: n/a")
            st.write(f"BIC: {bic:.3f}" if bic is not None else "BIC: n/a")
            if "error" in md:
                st.error(md["error"])


def _metrics_row(out: ModelOutput) -> pd.DataFrame:
    from app_modules.metrics import in_sample_metrics, out_sample_metrics
    ism = in_sample_metrics(train_y_log, out.fitted_log)
    osm = out_sample_metrics(test_y_log, out.forecast_log)
    return pd.DataFrame([{
        "Method": out.method,
        "IS MAE": ism["is_mae"],
        "IS RMSE": ism["is_rmse"],
        "AIC": out.aic if out.aic is not None else np.nan,
        "BIC": out.bic if out.bic is not None else np.nan,
        "OOS MAE": osm["oos_mae"],
        "OOS RMSE": osm["oos_rmse"],
    }])


def _run_long_forecast(method: str, horizon: int = LONG_HORIZON) -> pd.Series:
    """Refit a single method on the full sample and return a log-space forecast."""
    future_pce = None
    out = run_method(
        method,
        train_y_log=full_y_log,
        train_pce_log=full_pce_log,
        horizon=horizon,
        future_pce_log=future_pce,
        is_pce_series=is_pce,
    )
    return out.forecast_log


# ---------------------------------------------------------------------------
# Session state cache so "Run" persists across reruns
# ---------------------------------------------------------------------------
if "last_run_key" not in st.session_state:
    st.session_state["last_run_key"] = None
    st.session_state["result"] = None

run_key = (mode, series_name, method)

if run_clicked:
    st.session_state["last_run_key"] = run_key
    st.session_state["result"] = None  # force recompute

if st.session_state["last_run_key"] != run_key:
    st.info("Configuration changed. Click **Run** to refit.")
    st.stop()

if st.session_state["last_run_key"] is None:
    st.info("Choose a series and method in the sidebar, then click **Run**.")
    st.stop()


# ---------------------------------------------------------------------------
# Single Model mode
# ---------------------------------------------------------------------------
if mode == "Single Model":
    st.subheader(f"{method} — {series_name}")

    with st.spinner(f"Fitting {method}..."):
        try:
            out = run_method(
                method,
                train_y_log=train_y_log,
                train_pce_log=train_pce_log,
                horizon=TEST_HORIZON,
                is_pce_series=is_pce,
            )
        except Exception as e:
            st.error(f"{method} failed: {e}")
            st.stop()

    fig = plot_single_forecast(
        train_y_log=train_y_log,
        test_y_log=test_y_log,
        fitted_log=out.fitted_log,
        forecast_log=out.forecast_log,
        title=f"{method} fit & 2024–2025 forecast — {series_name}",
    )
    st.plotly_chart(fig, use_container_width=True)

    _render_single_diagnostics(out)

    st.markdown("**Metrics (log space)**")
    st.dataframe(
        _metrics_row(out).set_index("Method").round(4),
        use_container_width=True,
    )

    # 10-year true forecast
    st.markdown("---")
    st.subheader("10-year true forecast (refit on 1959–2025, project to 2035)")
    with st.spinner(f"Refitting {method} on full sample..."):
        try:
            long_fc = _run_long_forecast(method, horizon=LONG_HORIZON)
        except Exception as e:
            st.error(f"Long forecast failed: {e}")
            long_fc = pd.Series(dtype=float)

    if len(long_fc) > 0:
        fig_long = plot_long_forecast(
            full_history_log=full_y_log,
            projections={method: long_fc},
            title=f"{method} — 10-year projection ({full_y_log.index[-1].year + 1}–{full_y_log.index[-1].year + LONG_HORIZON})",
        )
        st.plotly_chart(fig_long, use_container_width=True)

# ---------------------------------------------------------------------------
# Horse Race mode
# ---------------------------------------------------------------------------
else:
    st.subheader(f"Horse race — {series_name}")
    st.warning(
        "⚠ Small-sample caveat: only 65 training observations. Results from "
        "**LSTM** and **LightGBM** can be unstable on data this short; treat "
        "them as illustrative rather than authoritative."
    )

    with st.spinner("Fitting all 7 methods..."):
        outputs, table = run_horse_race(
            train_y_log=train_y_log,
            train_pce_log=train_pce_log,
            test_y_log=test_y_log,
            horizon=TEST_HORIZON,
            is_pce_series=is_pce,
        )

    fig = plot_horse_race(
        train_y_log=train_y_log,
        test_y_log=test_y_log,
        outputs=outputs,
        title=f"All methods on {series_name} (log space)",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("**Metrics (log space)**")
    styled = table.set_index("Method").round(4)
    st.dataframe(styled, use_container_width=True)

    # Winners: lowest RMSE in-sample and out-of-sample (where available)
    is_valid = table.dropna(subset=["IS RMSE"])
    if not is_valid.empty:
        is_winner = is_valid.loc[is_valid["IS RMSE"].idxmin()]
        st.info(
            f"**In-sample winner (lowest IS RMSE): {is_winner['Method']}** "
            f"— IS RMSE = {is_winner['IS RMSE']:.4f}, "
            f"IS MAE = {is_winner['IS MAE']:.4f}"
        )

    oos_valid = table.dropna(subset=["OOS RMSE"])
    if not oos_valid.empty:
        oos_winner = oos_valid.loc[oos_valid["OOS RMSE"].idxmin()]
        st.success(
            f"**Out-of-sample winner (lowest OOS RMSE): {oos_winner['Method']}** "
            f"— OOS RMSE = {oos_winner['OOS RMSE']:.4f}, "
            f"OOS MAE = {oos_winner['OOS MAE']:.4f}"
        )

    # Show any errors encountered
    errored = [o for o in outputs if o.metadata.get("error")]
    if errored:
        with st.expander(f"{len(errored)} method(s) errored", expanded=False):
            for o in errored:
                st.write(f"**{o.method}**: {o.metadata['error']}")

    # 10-year true forecast — run all 7 on full sample
    st.markdown("---")
    st.subheader("10-year true forecast (refit on 1959–2025, project to 2035)")
    projections: dict[str, pd.Series] = {}
    progress = st.progress(0.0, text="Refitting on full sample...")
    for i, m in enumerate(METHODS):
        try:
            projections[m] = _run_long_forecast(m, horizon=LONG_HORIZON)
        except Exception as e:
            st.warning(f"{m} long forecast failed: {e}")
            projections[m] = pd.Series(dtype=float)
        progress.progress((i + 1) / len(METHODS), text=f"Done: {m}")
    progress.empty()

    fig_long = plot_long_forecast(
        full_history_log=full_y_log,
        projections=projections,
        title=f"All methods — 10-year projection ({full_y_log.index[-1].year + 1}–{full_y_log.index[-1].year + LONG_HORIZON})",
    )
    st.plotly_chart(fig_long, use_container_width=True)
