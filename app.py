"""Streamlit app: BEA PCE Fisher Price Index forecasting.

Three modes, organised along two axes — WHAT is compared, and HOW accuracy is
measured:

1. Single Model  — one method on one series, with its full specification.
2. Horse Race    — every method on one series.
3. Summary       — every method across every series.

Horse Race and Summary each take an evaluation basis:
  * fixed   — the 2024-25 backtest. Two observations, so one unusual year can
              decide the winner.
  * rolling — expanding-origin replay (~31 origins). Far more reliable.

Every mode also renders a 10-year TRUE forecast (refit on the full 1959-2025
sample, project to 2035), independent of how accuracy was scored.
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
from app_modules.trends import fit_log_trend, annual_growth_pct
from app_modules.model_spec import significant_terms
from app_modules.summary_eval import (
    evaluate_series_set,
    summary_table,
    head_to_head,
    pair_records,
    vs_benchmark,
    era_table,
    BASIS_FIXED,
    BASIS_ROLLING,
)
from app_modules.plots import (
    plot_single_forecast,
    plot_horse_race,
    plot_long_forecast,
    plot_rolling_by_era,
    plot_rolling_over_time,
    plot_summary_medians,
    plot_head_to_head,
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
        options=["Single Model", "Horse Race", "Summary (all series)"],
        help=(
            "Single Model fits one method on one series. Horse Race compares every "
            "method on one series. Summary aggregates across every series. Horse Race "
            "and Summary both let you choose how accuracy is measured."
        ),
    )

    series_options = available_series()
    default_idx = series_options.index("New motor vehicles (55)") if "New motor vehicles (55)" in series_options else 0
    if mode != "Summary (all series)":
        series_name = st.selectbox("Series", options=series_options, index=default_idx)
    else:
        series_name = series_options[default_idx]   # unused, keeps the run key stable

    method = None
    roll_min_train = DEFAULT_MIN_TRAIN
    hr_basis = BASIS_FIXED
    hr_slow = False
    sum_basis = BASIS_FIXED
    sum_n = len(series_options)
    sum_slow = False


    def _basis_label(b: str) -> str:
        return ("Fixed 2024–25 backtest (fast)" if b == BASIS_FIXED
                else "Rolling origins (reliable, slow)")

    if mode == "Single Model":
        method = st.selectbox("Method", options=METHODS, index=0)
    elif mode == "Horse Race":
        hr_basis = st.radio(
            "Evaluation basis",
            options=[BASIS_FIXED, BASIS_ROLLING],
            format_func=_basis_label,
            help=(
                "Fixed scores every method on the 2 observations in 2024–25, so one "
                "unusual year can decide the winner. Rolling replays ~31 origins "
                "through history — far more reliable. The 10-year projection is shown "
                "either way."
            ),
        )
        if hr_basis == BASIS_ROLLING:
            roll_min_train = st.slider(
                "Minimum training years", min_value=25, max_value=45,
                value=DEFAULT_MIN_TRAIN, step=1,
                help=(
                    "Training years before the first origin. All methods run at 25, "
                    "but ARDL fits ~10 parameters, so fewer than ~35 observations "
                    "gives unreliable coefficients. Lower = more origins, noisier fits."
                ),
            )
        hr_slow = st.checkbox(
            "Include LightGBM (slower)", value=False,
            help=(
                "LightGBM is the only remaining method with a noticeable fit cost. "
                "On the rolling basis it refits at every origin."
            ),
        )
    elif mode == "Summary (all series)":
        sum_basis = st.radio(
            "Evaluation basis",
            options=[BASIS_FIXED, BASIS_ROLLING],
            format_func=lambda b: (
                "Fixed 2024–25 backtest (fast)" if b == BASIS_FIXED
                else "Rolling origins (reliable, slow)"
            ),
            help=(
                "The fixed backtest scores 2 observations per series and is quick. "
                "Rolling replays ~31 origins per series — far more trustworthy, but "
                "it takes several minutes across the full set."
            ),
        )
        sum_n = st.slider(
            "Number of series", min_value=10, max_value=len(series_options),
            value=len(series_options), step=1,
            help="Lower this to preview quickly before running the full set.",
        )
        sum_slow = st.checkbox(
            "Include LightGBM (slower)", value=False,
            help="LightGBM refits for every series, and for every origin on the rolling basis.",
        )
        if sum_basis == BASIS_ROLLING and sum_n > 25:
            st.caption(
                f"⏳ Rolling over {sum_n} series is ~{max(1, round(sum_n * 0.2))}–"
                f"{max(1, round(sum_n * 0.3))} min on Cloud. Results are cached per "
                "series, so if it restarts it resumes rather than starting over — "
                "just click **Run** again and it will finish quickly. Leave the tab "
                "open while it works."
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
if mode != "Summary (all series)":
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


def _render_spec(out: ModelOutput, show_diff_warning: bool = True) -> None:
    """Coefficients with inference, plus fit statistics and the raw summary.

    ``show_diff_warning`` is turned off where the caller already displays the
    differencing banner, so the caution appears once rather than twice.
    """
    md = out.metadata or {}
    tbl = md.get("coef_table")
    if tbl is None or not isinstance(tbl, pd.DataFrame) or tbl.empty:
        st.info("No coefficient table available for this method.")
        return

    differenced = bool(md.get("differenced"))
    if differenced and show_diff_warning:
        st.warning(
            "**Estimated in first differences.** Every term below is a Δ (change), so "
            "the coefficients describe growth rates, not levels. They are not comparable "
            "with a levels specification."
        )

    show = tbl.drop(columns=[c for c in ("_raw",) if c in tbl.columns])
    st.dataframe(
        show.set_index("Term").style.format({
            "Coefficient": "{:.4f}", "Std. error": "{:.4f}", "t": "{:.2f}",
            "p-value": "{:.4f}", "CI 2.5%": "{:.4f}", "CI 97.5%": "{:.4f}",
        }),
        width='stretch',
    )
    st.caption("Significance: `***` p<0.001 · `**` p<0.01 · `*` p<0.05 · `.` p<0.10")

    sig = significant_terms(tbl)
    if sig:
        st.caption(f"Significant at 5% (excluding the intercept): **{', '.join(sig)}**")
    else:
        st.caption("No regressor is significant at the 5% level.")

    stats = md.get("fit_stats") or {}
    if stats:
        cols = st.columns(min(len(stats), 5))
        for col, (k, v) in zip(cols, stats.items()):
            col.metric(k, f"{v:,.0f}" if k in ("Observations", "Residual df") else f"{v:,.2f}")
        st.caption(
            "R² is omitted deliberately: statsmodels does not report it for ARDL, and on a "
            "differenced equation it would sit on the differenced scale — not comparable "
            "across specifications."
        )

    raw = md.get("summary_text") or ""
    if raw:
        with st.expander("Raw statsmodels output", expanded=False):
            st.code(raw, language="text")


@st.dialog("Model specification", width="large")
def _spec_dialog(out: ModelOutput) -> None:
    st.markdown(f"### {out.method} — {series_name}")
    spec = (out.metadata or {}).get("spec")
    if spec:
        st.caption(f"Specification: `{spec}`")
    _render_spec(out)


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
        with st.expander("OLS specification & coefficients", expanded=True):
            st.write(f"**Spec:** `{md.get('spec', '')}`")
            _render_spec(out)
    elif out.method == "ARDL":
        with st.expander("ARDL specification & coefficients", expanded=True):
            # Banner first: it explains the transform the coefficients live on.
            _render_diff_banner(md.get("differenced"))
            st.markdown("**Estimated equation**")
            _render_spec(out, show_diff_warning=False)
            st.markdown("---")
            st.markdown("**Selection & diagnostics**")
            st.write(f"**Stationarity verdict:** `{md.get('verdict', '?')}`")
            st.write(
                f"ADF p = {md.get('adf_p'):.4f}, "
                f"KPSS p = {md.get('kpss_p'):.4f}, "
                f"LS stat = {md.get('ls_stat'):.4f}"
            )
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


TREND_START_YEAR = 1980


def _long_trend_lines(horizon: int = LONG_HORIZON) -> dict[str, pd.Series]:
    """Log-linear reference trends spanning history plus the projection window."""
    last_year = int(full_y_log.index[-1].year)
    future_idx = pd.DatetimeIndex(
        [pd.Timestamp(f"{last_year + i + 1}-01-01") for i in range(horizon)]
    )
    span = full_y_log.index.append(future_idx)

    out: dict[str, pd.Series] = {}
    full = fit_log_trend(full_y_log, span, start_year=None)
    if full is not None:
        out["Full-sample trend"] = full
    recent = fit_log_trend(full_y_log, span, start_year=TREND_START_YEAR)
    if recent is not None:
        out[f"Post-{TREND_START_YEAR} trend"] = recent
    return out


def _render_trend_caption() -> None:
    g_full = annual_growth_pct(full_y_log)
    g_recent = annual_growth_pct(full_y_log, start_year=TREND_START_YEAR)
    bits = []
    if g_full is not None:
        bits.append(f"full sample **{g_full:+.2f}%/yr**")
    if g_recent is not None:
        bits.append(f"post-{TREND_START_YEAR} **{g_recent:+.2f}%/yr**")
    if bits:
        st.caption(
            "Reference trends (thin, no markers) are log-linear fits extended through the "
            f"projection window — {' · '.join(bits)}. They are context for the model paths, "
            "not forecasts from the horse race."
        )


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
# every method from scratch on every click.
# ---------------------------------------------------------------------------
if "last_run_key" not in st.session_state:
    st.session_state["last_run_key"] = None
    st.session_state["result"] = None

run_key = (mode, series_name, method, hr_basis, roll_min_train, hr_slow,
           sum_basis, sum_n, sum_slow)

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
    """Score every method on one series, then refit on the full sample.

    Accuracy comes from either the fixed 2024-25 split or an expanding-origin
    replay; the 10-year projection is produced either way, since it does not
    depend on how accuracy was measured.
    """
    methods = default_methods(include_slow=hr_slow)
    payload: dict = {
        "basis": hr_basis, "methods": methods,
        "outputs": None, "table": None,          # fixed basis
        "df": None, "error": None, "roll_errors": {},   # rolling basis
        "projections": {}, "long_errors": {},
    }

    if hr_basis == BASIS_ROLLING:
        bar = st.progress(0.0, text="Replaying history...")

        def _tick(frac: float, label: str) -> None:
            bar.progress(min(frac, 1.0), text=f"Replaying history — {label}")

        roll_errors: dict = {}
        try:
            payload["df"] = rolling_evaluate(
                y_log=full_y_log,
                pce_log=full_pce_log,
                horizon=TEST_HORIZON,
                min_train=roll_min_train,
                methods=methods,
                is_pce_series=is_pce,
                progress_cb=_tick,
                errors_out=roll_errors,
            )
            payload["roll_errors"] = roll_errors
        except Exception as e:
            payload["error"] = str(e)
        finally:
            bar.empty()
    else:
        with st.spinner(f"Fitting {len(methods)} methods..."):
            outputs, table = run_horse_race(
                train_y_log=train_y_log,
                train_pce_log=train_pce_log,
                test_y_log=test_y_log,
                horizon=TEST_HORIZON,
                methods=methods,
                future_pce_log=backtest_pce_log,
                is_pce_series=is_pce,
            )
        payload["outputs"] = outputs
        payload["table"] = table

    projections: dict[str, pd.Series] = {}
    progress = st.progress(0.0, text="Refitting on the full sample...")
    for i, m in enumerate(methods):
        if not cbo_ok and not is_pce and m in CONDITIONAL_METHODS:
            payload["long_errors"][m] = cbo_msg
            projections[m] = pd.Series(dtype=float)
        else:
            try:
                projections[m] = _run_long_forecast(m, horizon=LONG_HORIZON)
            except Exception as e:
                payload["long_errors"][m] = str(e)
                projections[m] = pd.Series(dtype=float)
        progress.progress((i + 1) / len(methods), text=f"Done: {m}")
    progress.empty()
    payload["projections"] = projections
    return payload


@st.cache_data(show_spinner=False)
def _cached_series_eval(series_name: str, basis: str, min_train: int, include_slow: bool):
    """Evaluate ONE series and cache the result.

    The rolling summary over all 78 series is ~14,500 model fits and can run for
    15-20 minutes on Streamlit Cloud — long enough that the browser websocket
    drops and the script reruns from the top. Caching per series makes that
    restart cheap: every finished series is a cache hit, so the rerun races
    through completed work and resumes where it left off, and eventually
    finishes. It also makes re-viewing the same configuration instant.
    """
    methods = default_methods(include_slow=include_slow)
    pce_log = get_pce().set_index("ds")["y_log"]
    per, raw = evaluate_series_set(
        series_names=[series_name],
        pce_log=pce_log,
        methods=methods,
        basis=basis,
        train_end_year=TRAIN_END_YEAR,
        horizon=TEST_HORIZON,
        min_train=min_train,
    )
    return per, raw


def _compute_summary() -> dict:
    """Score every method on every series and aggregate.

    Loops one series at a time through the cache above so an interrupted run
    resumes instead of starting over.
    """
    payload: dict = {"per": None, "raw": None, "methods": [], "error": None}
    methods = default_methods(include_slow=sum_slow)
    payload["methods"] = methods
    names = available_series()[:sum_n]
    bar = st.progress(0.0, text="Scoring series...")

    per_parts, raw_parts = [], []
    try:
        for i, name in enumerate(names):
            per1, raw1 = _cached_series_eval(name, sum_basis, roll_min_train, sum_slow)
            if per1 is not None and not per1.empty:
                per_parts.append(per1)
            if raw1 is not None and not raw1.empty:
                raw_parts.append(raw1)
            bar.progress((i + 1) / len(names), text=f"Scoring — {name[:44]}")
        payload["per"] = pd.concat(per_parts) if per_parts else pd.DataFrame()
        payload["raw"] = (pd.concat(raw_parts, ignore_index=True)
                          if raw_parts else pd.DataFrame())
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
        st.session_state["result"] = _compute_summary()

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
            trend_lines=_long_trend_lines(LONG_HORIZON),
        )
        st.plotly_chart(fig_long, width='stretch')
        _render_trend_caption()

# ---------------------------------------------------------------------------
# Horse Race mode
# ---------------------------------------------------------------------------
elif mode == "Horse Race":
    _rolling = payload["basis"] == BASIS_ROLLING
    st.subheader(
        f"Horse race — {series_name}"
        + ("  ·  rolling origins" if _rolling else "  ·  fixed 2024–25 split")
    )
    st.warning(
        "⚠ Small-sample caveat: only 65 training observations. **LightGBM** can be "
        "unstable on data this short; treat it as illustrative rather than authoritative."
    )


    if payload["basis"] == BASIS_FIXED:
        outputs = payload["outputs"]
        table = payload["table"]
        st.info(
            "Scored on the **fixed 2024–25 split — 2 observations**. One unusual year can "
            "decide the winner here; switch the evaluation basis to **Rolling origins** in "
            "the sidebar for a ranking you can rely on."
        )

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

        # Click-to-inspect specifications. A modal keeps this page from growing an
        # inline coefficient table for every structural model.
        inspectable = [o for o in outputs
                       if o.method in CONDITIONAL_METHODS
                       and isinstance((o.metadata or {}).get("coef_table"), pd.DataFrame)
                       and not o.metadata["coef_table"].empty]
        if inspectable:
            st.markdown("**Inspect a model specification**")
            cols = st.columns(len(inspectable) + 2)
            for col, o in zip(cols, inspectable):
                if col.button(f"🔍 {o.method}", key=f"spec_{o.method}", width='stretch'):
                    _spec_dialog(o)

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
                st.warning(
                    f"➖ Below the benchmark: {', '.join(lost)}. These ran fine — they "
                    "simply did not beat a random walk on this series, so their extra "
                    "complexity bought nothing here."
                )
            if not beat:
                st.warning(
                    "No method beat a random walk with drift on this series. That is a "
                    "legitimate result worth reporting, not a bug."
                )

        # Show any errors encountered
        errored = [o for o in outputs if o.metadata.get("error")]
        if errored:
            with st.expander(f"⚠ {len(errored)} method(s) errored", expanded=True):
                for o in errored:
                    st.write(f"**{o.method}**: {o.metadata['error']}")


    else:
        if payload["error"]:
            st.error(payload["error"])
            st.stop()

        df = payload["df"]
        methods = payload["methods"]
        if df is None or df.empty:
            st.error("No forecasts were produced. Try lowering the minimum training years.")
            st.stop()

        produced = set(df["method"].unique())
        missing = [m for m in methods if m not in produced]
        roll_errors = payload.get("roll_errors") or {}
        if missing:
            st.error(
                "**These methods produced no forecasts at all: "
                f"{', '.join(missing)}.** They raised at every origin — this is a real "
                "failure, not a benchmark loss. Details below."
            )
        if roll_errors:
            with st.expander(
                f"⚠ {len(roll_errors)} method(s) raised errors during the replay",
                expanded=bool(missing),
            ):
                for m, (n, msg) in roll_errors.items():
                    st.write(f"**{m}** — failed at {n} origin(s). Last error:")
                    st.code(msg, language="text")

        n_org = df["origin"].nunique()
        per_method = len(df) // max(len(df["method"].unique()), 1)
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
                st.warning(
                    f"➖ Below the benchmark: {', '.join(lost)}. These ran fine — they "
                    "simply did not beat a random walk across these origins."
                )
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


    # --- 10-year projection: shown on both evaluation bases ----------------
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
        trend_lines=_long_trend_lines(LONG_HORIZON),
    )
    st.plotly_chart(fig_long, width='stretch')
    _render_trend_caption()


# ---------------------------------------------------------------------------
# Summary mode — aggregate across every series
# ---------------------------------------------------------------------------
else:
    st.subheader("Summary — model performance across the full dataset")

    if payload["error"]:
        st.error(payload["error"])
        st.stop()

    per = payload["per"]
    raw = payload["raw"]
    methods = payload["methods"]
    if per is None or per.empty:
        st.error("No results were produced.")
        st.stop()

    basis_label = (
        "rolling origins (≈31 per series)" if sum_basis == BASIS_ROLLING
        else f"the fixed {backtest_years[0]}–{backtest_years[-1]} backtest (2 obs per series)"
    )
    st.caption(
        f"Scored **{per.shape[0]} series** × **{per.shape[1]} methods** on {basis_label}. "
        "All figures are RMSE in log space; lower is better."
    )
    if sum_basis == BASIS_FIXED:
        st.warning(
            "⚠ On the fixed basis each series contributes only 2 observations, so this "
            "ranking is noisy. Switch to **Rolling origins** in the sidebar for a "
            "conclusion you can rely on."
        )

    summary = summary_table(per)
    st.markdown("**Overall ranking**")
    st.plotly_chart(
        plot_summary_medians(summary, title="Median RMSE across series"),
        width='stretch',
    )
    st.dataframe(summary.set_index("Method").round(4), width='stretch')
    _render_footnote(list(summary["Method"]))

    st.markdown("---")
    st.markdown("**Against the naive benchmark**")
    vb = vs_benchmark(per, benchmark=NAIVE)
    if not vb.empty:
        st.dataframe(vb.set_index("Method").round(2), width='stretch')
        clear = vb[vb["Win rate %"] >= 50]["Method"].tolist()
        weak = vb[vb["Win rate %"] < 50]["Method"].tolist()
        if clear:
            st.success(f"✅ Beat a random walk on most series: {', '.join(clear)}")
        if weak:
            st.warning(
                f"➖ Below a random walk on most series: {', '.join(weak)}. These ran "
                "fine — they are simply not earning their complexity."
            )

    st.markdown("---")
    st.markdown("**Key match-ups**")
    pr = pair_records(per, [("ARDL", "OLS"), ("ARDL", NAIVE), ("OLS", NAIVE)])
    if not pr.empty:
        st.dataframe(pr.set_index("Match-up").round(4), width='stretch')

    st.markdown("**Every pairing** — read as: row method beats column method on X% of series")
    h2h = head_to_head(per)
    if not h2h.empty:
        st.plotly_chart(
            plot_head_to_head(h2h, title="Pairwise win rates (%)"),
            width='stretch',
        )

    if sum_basis == BASIS_ROLLING and raw is not None and not raw.empty:
        st.markdown("---")
        st.markdown("**Does the ranking survive the inflation shock?**")
        et = era_table(raw, methods, shock_start=SHOCK_START)
        if not et.empty:
            st.plotly_chart(
                plot_rolling_by_era(et, title="Pooled RMSE by era, all series"),
                width='stretch',
            )
            st.dataframe(et.set_index("Method").round(4), width='stretch')

    with st.expander("How to read this", expanded=False):
        st.markdown(
            f"""
Each series is scored independently, then the results are aggregated, so no single
category can decide the ranking.

- **Median RMSE** — the typical error across series. More robust than the mean,
  which a few volatile categories (fuel, used cars) would dominate.
- **Best on N series** — how often a method is the outright winner. A method can
  have a good median without ever winning, and vice versa.
- **Win rate** — the share of series where one method beats another. This is the
  fairest head-to-head, since it does not let one badly-behaved series swing the result.

OLS and ARDL are marked {FOOTNOTE_MARK}: they receive the actual PCE path, while the
univariate methods forecast without it. Their numbers are conditional and flattered
relative to the rest.
"""
        )
