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
from app_modules.cbo_loader import (
    project_pce_log,
    actual_pce_log_path,
    cbo_coverage,
)
from app_modules.horse_race import (
    METHODS,
    NAIVE,
    run_method,
    run_horse_race,
    ModelOutput,
)
from app_modules.rolling_eval import (
    rolling_evaluate,
    summarize,
    summarize_by_era,
    beats_benchmark,
    default_methods,
    n_origins,
    DEFAULT_MIN_TRAIN,
    SHOCK_START,
)
from app_modules.plots import (
    plot_single_forecast,
    plot_horse_race,
    plot_long_forecast,
    plot_rolling_by_era,
    plot_rolling_over_time,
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
        options=["Single Model", "Horse Race", "Rolling Evaluation"],
        help=(
            "Single Model fits one method. Horse Race fits all methods on the "
            "fixed 2024–25 split. Rolling Evaluation replays history across many "
            "origins for a far more reliable ranking."
        ),
    )

    series_options = available_series()
    default_idx = series_options.index("New motor vehicles (55)") if "New motor vehicles (55)" in series_options else 0
    series_name = st.selectbox("Series", options=series_options, index=default_idx)

    method = None
    roll_min_train = DEFAULT_MIN_TRAIN
    roll_slow = False
    if mode == "Single Model":
        method = st.selectbox("Method", options=METHODS, index=0)
    elif mode == "Rolling Evaluation":
        roll_min_train = st.slider(
            "Minimum training years", min_value=25, max_value=45,
            value=DEFAULT_MIN_TRAIN, step=1,
            help=(
                "Training years before the first origin. All methods run at 25, "
                "but ARDL fits ~10 parameters, so fewer than ~35 observations "
                "gives unreliable coefficients. Lower = more origins, noisier fits."
            ),
        )
        roll_slow = st.checkbox(
            "Include LightGBM + LSTM (slow)", value=False,
            help="Adds roughly a minute per run; the LSTM retrains at every origin.",
        )

    st.markdown("---")
    st.caption(
        f"**Fixed split:** train ≤ {TRAIN_END_YEAR} · test {TRAIN_END_YEAR + 1}–{TRAIN_END_YEAR + TEST_HORIZON} (h={TEST_HORIZON})."
    )
    st.caption(f"**10-year projection:** refit on full sample, forecast h={LONG_HORIZON}.")
    _cbo_lo, _cbo_hi = cbo_coverage()
    st.caption(
        f"**PCE path (OLS/ARDL exog):** actual BEA in the backtest · "
        f"CBO {_cbo_lo}–{_cbo_hi} chained onto the BEA level for the projection."
    )

    run_clicked = st.button("Run", type="primary", width='stretch')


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
# Exogenous PCE paths for the structural models (OLS, ARDL)
#
#   Backtest  -> ACTUAL BEA PCE over 2024-2025. This makes the backtest a
#                CONDITIONAL forecast: given the true PCE path, how well does
#                the category equation do? It isolates category-model skill
#                from PCE-forecast error, at the cost of no longer being a
#                pure out-of-sample test.
#   10-year   -> CBO growth rates chained onto the last actual BEA level.
# ---------------------------------------------------------------------------
backtest_years = [TRAIN_END_YEAR + i + 1 for i in range(TEST_HORIZON)]
try:
    backtest_pce_log = actual_pce_log_path(full_pce_log, backtest_years)
except Exception as e:
    st.error(f"Could not build the actual PCE path for the backtest: {e}")
    st.stop()

try:
    long_pce_log = project_pce_log(
        last_actual_year=int(full_pce_log.index[-1].year),
        last_actual_log_level=float(full_pce_log.iloc[-1]),
        horizon=LONG_HORIZON,
    )
    cbo_ok, cbo_msg = True, ""
except Exception as e:
    long_pce_log = None
    cbo_ok, cbo_msg = False, str(e)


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
def _render_diff_banner(differenced):
    """State plainly whether the ARDL equation was estimated in differences."""
    if differenced:
        st.warning(
            "**Differenced.** The series tested non-stationary, so the equation is "
            "estimated in first differences: Δlog y on Δlog pce and differenced "
            "break dummies (a level shift becomes a pulse, a trend shift becomes a "
            "step). Forecasts are integrated back to log levels."
        )
    elif differenced is False:
        st.info("**Levels.** The series tested stationary; the equation is estimated in log levels.")


def _years(dates) -> list[int]:
    return [pd.Timestamp(d).year for d in (dates or [])]


def _render_breakpoints(pelt_dates, ls_dates) -> None:
    """Show the two independent break estimates side by side.

    PELT (used to build the DU/DT dummies) and Lee-Strazicich (estimated inside
    the unit-root test) locate breaks by completely different routes, so
    agreement between them is a genuine robustness check. LS breaks are
    reported only — they do not enter the ARDL design matrix.
    """
    pelt_y, ls_y = _years(pelt_dates), _years(ls_dates)
    st.write(f"**PELT breakpoints (used for dummies):** {pelt_y if pelt_y else 'none detected'}")
    st.write(f"**Lee–Strazicich breakpoints (reported only):** {ls_y if ls_y else 'n/a'}")

    if pelt_y and ls_y:
        close = [(p, l) for p in pelt_y for l in ls_y if abs(p - l) <= 2]
        if close:
            pairs = ", ".join(f"{p}≈{l}" for p, l in close)
            st.caption(f"✓ The two methods agree within 2 years on: {pairs}.")
        else:
            st.caption(
                "⚠ The two methods locate different break dates. Treat the break "
                "specification as uncertain for this series."
            )


def _render_single_diagnostics(out: ModelOutput):
    md = out.metadata or {}
    if out.method == NAIVE:
        with st.expander("Benchmark diagnostics", expanded=True):
            st.write(f"**Spec:** `{md.get('spec', '')}`")
            st.write(
                f"**Drift (mu):** {md.get('drift', float('nan')):.5f} in logs "
                f"≈ **{md.get('drift_pct', float('nan')):.2f}% per year**"
            )
            st.write(f"**Residual sigma:** {md.get('sigma', float('nan')):.5f}")
            st.caption(
                "This is the floor. Any method that does not beat it out-of-sample "
                "is not earning its complexity."
            )
    elif out.method == "OLS":
        with st.expander("OLS diagnostics", expanded=True):
            st.write(f"**Spec:** `{md.get('spec', '')}`")
            params = md.get("params", {})
            if params:
                st.write("**Coefficients**")
                st.dataframe(
                    pd.DataFrame({"coef": params}).round(4),
                    width='stretch',
                )
    elif out.method == "ARDL":
        with st.expander("ARDL diagnostics", expanded=True):
            st.write(f"**Stationarity verdict:** `{md.get('verdict', '?')}`")
            st.write(
                f"ADF p = {md.get('adf_p'):.4f}, "
                f"KPSS p = {md.get('kpss_p'):.4f}, "
                f"LS stat = {md.get('ls_stat'):.4f}"
            )
            _render_diff_banner(md.get("differenced"))
            _render_breakpoints(md.get("breakpoints", []), md.get("ls_breakpoints", []))
            st.write(f"**Chosen ARDL lag (p):** {md.get('chosen_lags')}")
            st.write(f"**Distributed-lag order on log_pce (q):** {md.get('dl_order')}")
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


CONDITIONAL_METHODS = ("OLS", "ARDL")
FOOTNOTE_MARK = "†"


def _mark_conditional(table: pd.DataFrame) -> pd.DataFrame:
    """Flag the rows whose test-period errors are conditional on the true PCE path.

    Without this the metrics table invites a straight cross-method comparison,
    but OLS and ARDL are handed the actual 2024-25 PCE while the five
    univariate methods forecast blind.
    """
    if is_pce:
        return table
    marked = table.copy()
    marked["Method"] = [
        f"{m} {FOOTNOTE_MARK}" if m in CONDITIONAL_METHODS else m
        for m in marked["Method"]
    ]
    return marked


def _render_footnote(methods_shown) -> None:
    if is_pce:
        return
    flagged = [m for m in methods_shown if m in CONDITIONAL_METHODS]
    if not flagged:
        return
    verb = "receive" if len(flagged) > 1 else "receives"
    st.caption(
        f"{FOOTNOTE_MARK} **{' and '.join(flagged)}** {verb} the *actual* "
        f"{backtest_years[0]}–{backtest_years[-1]} PCE index as an exogenous regressor, so the "
        "OOS columns are **conditional** on a known PCE path. The other methods are "
        "univariate and forecast without it — the OOS columns are not directly "
        "comparable across the two groups."
    )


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
    """Refit a single method on the full sample and return a log-space forecast.

    OLS/ARDL take the CBO-chained PCE path as their exogenous regressor. When
    the PCE aggregate itself is the selected series, the models forecast it
    directly (handing them CBO would make the horse race meaningless).
    """
    out = run_method(
        method,
        train_y_log=full_y_log,
        train_pce_log=full_pce_log,
        horizon=horizon,
        future_pce_log=long_pce_log,
        is_pce_series=is_pce,
    )
    return out.forecast_log


# ---------------------------------------------------------------------------
# Session state cache so "Run" persists across reruns
#
# Fitting happens ONLY when the cached payload is empty. Streamlit reruns the
# whole script on every widget interaction, so without this the app would refit
# all seven methods — including training the LSTM from scratch — on every click.
# ---------------------------------------------------------------------------
if "last_run_key" not in st.session_state:
    st.session_state["last_run_key"] = None
    st.session_state["result"] = None

run_key = (mode, series_name, method, roll_min_train, roll_slow)

if run_clicked:
    st.session_state["last_run_key"] = run_key
    st.session_state["result"] = None  # force recompute

if st.session_state["last_run_key"] != run_key:
    st.info("Configuration changed. Click **Run** to refit.")
    st.stop()

if st.session_state["last_run_key"] is None:
    st.info("Choose a series and method in the sidebar, then click **Run**.")
    st.stop()


def _compute_single() -> dict:
    """Fit one method on the backtest split, then refit on the full sample."""
    payload: dict = {"error": None, "out": None, "long_fc": pd.Series(dtype=float),
                     "long_error": None}
    with st.spinner(f"Fitting {method}..."):
        try:
            payload["out"] = run_method(
                method,
                train_y_log=train_y_log,
                train_pce_log=train_pce_log,
                horizon=TEST_HORIZON,
                future_pce_log=backtest_pce_log,
                is_pce_series=is_pce,
            )
        except Exception as e:
            payload["error"] = str(e)
            return payload

    with st.spinner(f"Refitting {method} on the full sample..."):
        if not cbo_ok and not is_pce:
            payload["long_error"] = cbo_msg
        else:
            try:
                payload["long_fc"] = _run_long_forecast(method, horizon=LONG_HORIZON)
            except Exception as e:
                payload["long_error"] = str(e)
    return payload


def _compute_race() -> dict:
    """Fit all seven methods on the backtest split, then refit on the full sample."""
    payload: dict = {"outputs": None, "table": None, "projections": {},
                     "long_errors": {}}
    with st.spinner("Fitting all 7 methods..."):
        outputs, table = run_horse_race(
            train_y_log=train_y_log,
            train_pce_log=train_pce_log,
            test_y_log=test_y_log,
            horizon=TEST_HORIZON,
            future_pce_log=backtest_pce_log,
            is_pce_series=is_pce,
        )
    payload["outputs"] = outputs
    payload["table"] = table

    projections: dict[str, pd.Series] = {}
    progress = st.progress(0.0, text="Refitting on the full sample...")
    for i, m in enumerate(METHODS):
        if not cbo_ok and not is_pce and m in ("OLS", "ARDL"):
            payload["long_errors"][m] = cbo_msg
            projections[m] = pd.Series(dtype=float)
        else:
            try:
                projections[m] = _run_long_forecast(m, horizon=LONG_HORIZON)
            except Exception as e:
                payload["long_errors"][m] = str(e)
                projections[m] = pd.Series(dtype=float)
        progress.progress((i + 1) / len(METHODS), text=f"Done: {m}")
    progress.empty()
    payload["projections"] = projections
    return payload


def _compute_rolling() -> dict:
    """Replay history: fit at every origin from `roll_min_train` onward."""
    payload: dict = {"df": None, "methods": [], "error": None}
    methods = default_methods(include_slow=roll_slow)
    payload["methods"] = methods
    bar = st.progress(0.0, text="Replaying history...")

    def _tick(frac: float, label: str) -> None:
        bar.progress(min(frac, 1.0), text=f"Replaying history — {label}")

    try:
        payload["df"] = rolling_evaluate(
            y_log=full_y_log,
            pce_log=full_pce_log,
            horizon=TEST_HORIZON,
            min_train=roll_min_train,
            methods=methods,
            is_pce_series=is_pce,
            progress_cb=_tick,
        )
    except Exception as e:
        payload["error"] = str(e)
    finally:
        bar.empty()
    return payload


if st.session_state["result"] is None:
    if mode == "Single Model":
        st.session_state["result"] = _compute_single()
    elif mode == "Horse Race":
        st.session_state["result"] = _compute_race()
    else:
        st.session_state["result"] = _compute_rolling()

payload = st.session_state["result"]


# ---------------------------------------------------------------------------
# Conditional-backtest notice (applies to the structural models only)
# ---------------------------------------------------------------------------
if not is_pce and mode == "Rolling Evaluation":
    st.caption(
        "ℹ️ **Conditional.** At every origin, OLS and ARDL receive the *actual* PCE index "
        "over the forecast window as their exogenous regressor, so their errors measure the "
        "category equation given a known PCE path. The univariate methods are unaffected."
    )
elif not is_pce:
    st.caption(
        f"ℹ️ **Conditional backtest.** OLS and ARDL take the *actual* BEA PCE index for "
        f"{backtest_years[0]}–{backtest_years[-1]} as their exogenous regressor, so their "
        "test-period errors measure the category equation given a known PCE path — not a "
        "pure out-of-sample forecast. The other five methods are univariate and unaffected. "
        "The 10-year projection instead uses CBO growth chained onto the BEA level."
    )


# ---------------------------------------------------------------------------
# Single Model mode
# ---------------------------------------------------------------------------
if mode == "Single Model":
    st.subheader(f"{method} — {series_name}")

    if payload["error"]:
        st.error(f"{method} failed: {payload['error']}")
        st.stop()
    out = payload["out"]

    fig = plot_single_forecast(
        train_y_log=train_y_log,
        test_y_log=test_y_log,
        fitted_log=out.fitted_log,
        forecast_log=out.forecast_log,
        title=f"{method} fit & 2024–2025 forecast — {series_name}",
    )
    st.plotly_chart(fig, width='stretch')

    _render_single_diagnostics(out)

    st.markdown("**Metrics (log space)**")
    st.dataframe(
        _mark_conditional(_metrics_row(out)).set_index("Method").round(4),
        width='stretch',
    )
    _render_footnote([out.method])

    # 10-year true forecast
    st.markdown("---")
    st.subheader("10-year true forecast (refit on 1959–2025, project to 2035)")
    if not is_pce and method in ("OLS", "ARDL"):
        st.caption("PCE path: CBO growth rates chained onto the actual BEA 2025 level.")
    long_fc = payload["long_fc"]
    if payload["long_error"]:
        st.error(f"Long forecast failed: {payload['long_error']}")

    if len(long_fc) > 0:
        fig_long = plot_long_forecast(
            full_history_log=full_y_log,
            projections={method: long_fc},
            title=f"{method} — 10-year projection ({full_y_log.index[-1].year + 1}–{full_y_log.index[-1].year + LONG_HORIZON})",
        )
        st.plotly_chart(fig_long, width='stretch')

# ---------------------------------------------------------------------------
# Horse Race mode
# ---------------------------------------------------------------------------
elif mode == "Horse Race":
    st.subheader(f"Horse race — {series_name}")
    st.warning(
        "⚠ Small-sample caveat: only 65 training observations. Results from "
        "**LSTM** and **LightGBM** can be unstable on data this short; treat "
        "them as illustrative rather than authoritative."
    )

    outputs = payload["outputs"]
    table = payload["table"]

    # ARDL differencing was previously invisible in this mode — surface it.
    ardl_out = next((o for o in outputs if o.method == "ARDL"), None)
    if ardl_out is not None and "differenced" in (ardl_out.metadata or {}):
        _render_diff_banner(ardl_out.metadata["differenced"])
        st.caption(
            f"ARDL order: p = {ardl_out.metadata.get('chosen_lags')} AR lag(s), "
            f"q = {ardl_out.metadata.get('dl_order')} distributed lag(s) on log_pce "
            f"(both chosen by BIC)."
        )

    fig = plot_horse_race(
        train_y_log=train_y_log,
        test_y_log=test_y_log,
        outputs=outputs,
        title=f"All methods on {series_name} (log space)",
    )
    st.plotly_chart(fig, width='stretch')

    st.markdown("**Metrics (log space)**")
    styled = _mark_conditional(table).set_index("Method").round(4)
    st.dataframe(styled, width='stretch')
    _render_footnote(list(table["Method"]))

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
        caveat = ""
        if not is_pce and oos_winner["Method"] in CONDITIONAL_METHODS:
            caveat = (
                f"  \n⚠️ The winner is a conditional model — it was given the actual "
                f"{backtest_years[0]}–{backtest_years[-1]} PCE path that the univariate "
                "methods had to forecast. Do not read this as beating them outright."
            )
        st.success(
            f"**Out-of-sample winner (lowest OOS RMSE): {oos_winner['Method']}** "
            f"— OOS RMSE = {oos_winner['OOS RMSE']:.4f}, "
            f"OOS MAE = {oos_winner['OOS MAE']:.4f}{caveat}"
        )

    # Benchmark comparison: who actually beat a random walk with drift?
    bench = table[table["Method"] == NAIVE]
    if not bench.empty and pd.notna(bench.iloc[0]["OOS RMSE"]):
        bench_rmse = float(bench.iloc[0]["OOS RMSE"])
        others = table[(table["Method"] != NAIVE) & table["OOS RMSE"].notna()]
        beat = others[others["OOS RMSE"] < bench_rmse]["Method"].tolist()
        lost = others[others["OOS RMSE"] >= bench_rmse]["Method"].tolist()
        st.markdown(
            f"**Versus the benchmark** (Naive RW+drift, OOS RMSE = {bench_rmse:.4f})"
        )
        if beat:
            st.success(f"✅ Beat the benchmark: {', '.join(beat)}")
        if lost:
            st.error(
                f"❌ Did **not** beat the benchmark: {', '.join(lost)} — "
                "on this series their extra complexity buys nothing."
            )
        if not beat:
            st.warning(
                "No method beat a random walk with drift on this series. That is a "
                "legitimate result worth reporting, not a bug."
            )

    # Show any errors encountered
    errored = [o for o in outputs if o.metadata.get("error")]
    if errored:
        with st.expander(f"{len(errored)} method(s) errored", expanded=False):
            for o in errored:
                st.write(f"**{o.method}**: {o.metadata['error']}")

    # 10-year true forecast — all 7 refit on the full sample
    st.markdown("---")
    st.subheader("10-year true forecast (refit on 1959–2025, project to 2035)")
    if not is_pce:
        st.caption("OLS/ARDL PCE path: CBO growth rates chained onto the actual BEA 2025 level.")
    projections = payload["projections"]
    for m, err in payload["long_errors"].items():
        st.warning(f"{m} long forecast failed: {err}")

    fig_long = plot_long_forecast(
        full_history_log=full_y_log,
        projections=projections,
        title=f"All methods — 10-year projection ({full_y_log.index[-1].year + 1}–{full_y_log.index[-1].year + LONG_HORIZON})",
    )
    st.plotly_chart(fig_long, width='stretch')

# ---------------------------------------------------------------------------
# Rolling Evaluation mode
# ---------------------------------------------------------------------------
else:
    st.subheader(f"Rolling evaluation — {series_name}")

    if payload["error"]:
        st.error(payload["error"])
        st.stop()

    df = payload["df"]
    methods = payload["methods"]
    if df is None or df.empty:
        st.error("No forecasts were produced. Try lowering the minimum training years.")
        st.stop()

    n_org = df["origin"].nunique()
    per_method = len(df) // max(len(methods), 1)
    st.caption(
        f"Trained at **{n_org} origins** ({df['origin'].min()}–{df['origin'].max()}), "
        f"forecasting h=1…{TEST_HORIZON} at each. That is **{per_method} forecast "
        f"observations per method**, versus **{TEST_HORIZON}** in the fixed backtest."
    )

    if n_org < 10:
        st.warning(
            f"⚠ Only **{n_org} origins** available — this series is too short "
            f"(starts {full_y_log.index[0].year}) for the rolling evaluation to be much "
            "more reliable than the fixed backtest. Lower the minimum training years to "
            "gain origins, at the cost of shakier coefficient estimates."
        )

    summary = summarize(df, methods)
    era = summarize_by_era(df, methods, shock_start=SHOCK_START)
    if not era.empty:
        empty_eras = [c for c in era.columns if c != "Method" and era[c].isna().all()]
        if empty_eras:
            st.info(
                "All origins fall in one regime, so the era split is not informative here "
                f"(no data for: {', '.join(empty_eras)})."
            )

    st.markdown("**Pooled accuracy across all origins (log space, best first)**")
    st.dataframe(summary.set_index("Method").round(4), width='stretch')
    _render_footnote(list(summary["Method"]))

    beat, lost, bench_rmse = beats_benchmark(summary)
    if np.isfinite(bench_rmse):
        st.markdown(f"**Versus the benchmark** (Naive RW+drift, RMSE = {bench_rmse:.4f})")
        if beat:
            st.success(f"✅ Beat the benchmark over {n_org} origins: {', '.join(beat)}")
        if lost:
            st.error(f"❌ Did **not** beat the benchmark: {', '.join(lost)}")
        if not beat:
            st.warning(
                "No method beat a random walk with drift across the full history. "
                "That is a legitimate finding, not a bug."
            )

    st.markdown("---")
    st.subheader("Does the ranking hold up across regimes?")
    if not era.empty:
        st.plotly_chart(
            plot_rolling_by_era(era, title=f"RMSE by era — {series_name}"),
            width='stretch',
        )
        st.dataframe(era.set_index("Method").round(4), width='stretch')
        cols = [c for c in era.columns if c != "Method"]
        if len(cols) == 2 and era[cols].notna().all(axis=None):
            w_calm = era.loc[era[cols[0]].idxmin(), "Method"]
            w_shock = era.loc[era[cols[1]].idxmin(), "Method"]
            if w_calm != w_shock:
                st.warning(
                    f"⚠ **The ranking flips.** {w_calm} wins in the calm period but "
                    f"{w_shock} wins during the inflation shock. A single-origin backtest "
                    "cannot detect this — and the 10-year projection starts from the "
                    "post-shock regime."
                )
            else:
                st.info(f"**{w_calm}** wins in both regimes — the ranking is stable here.")

    st.plotly_chart(
        plot_rolling_over_time(
            df, title=f"RMSE by target year — {series_name}", shock_start=SHOCK_START
        ),
        width='stretch',
    )

    with st.expander("What this does, and what it can't tell you", expanded=False):
        st.markdown(
            f"""
**How it works.** For each origin year T from {df['origin'].min()} to {df['origin'].max()},
the model is fitted on 1959–T and asked to forecast T+1…T+{TEST_HORIZON}, then scored
against what actually happened. The training window **expands** — it always starts at
1959 and grows by a year each time — because {len(full_y_log)} annual observations are
too few to discard early history.

**Why bother.** The fixed backtest scores every method on {TEST_HORIZON} observations,
where one unusual year decides the winner. This uses {per_method}.

**Limitations.**
- *Pseudo* out-of-sample: the BEA file is the current vintage, so each origin sees
  revised figures it could not have had at the time. A true real-time test needs data vintages.
- OLS and ARDL remain conditional on the actual PCE path at every origin.
- Skill at h=1–{TEST_HORIZON} says little about the 10-year projection.
"""
        )
