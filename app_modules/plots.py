"""Plotly chart builders used by the Streamlit app (log space throughout)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go


_MODEL_COLORS = {
    # Benchmark in neutral grey so the fitted methods read against it.
    "Naive RW+drift": "#7f7f7f",
    "OLS":       "#1f77b4",
    "ARDL":      "#ff7f0e",
    "AutoARIMA": "#2ca02c",
    "AutoETS":   "#d62728",
    "Theta":     "#9467bd",
    "LightGBM":  "#8c564b",
    "LSTM":      "#17becf",
    "Actual":    "#222222",
}


def _empty_series(s: pd.Series) -> bool:
    return s is None or len(s) == 0


def plot_single_forecast(
    train_y_log: pd.Series,
    test_y_log: pd.Series,
    fitted_log: pd.Series,
    forecast_log: pd.Series,
    title: str,
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(train_y_log.index), y=list(train_y_log.values),
        mode="lines", name="Train (actual, log)",
        line=dict(color=_MODEL_COLORS["Actual"], width=2),
    ))
    if not _empty_series(test_y_log):
        fig.add_trace(go.Scatter(
            x=list(test_y_log.index), y=list(test_y_log.values),
            mode="lines+markers", name="Test (actual, log)",
            line=dict(color=_MODEL_COLORS["Actual"], width=2, dash="dot"),
            marker=dict(size=6),
        ))
    if not _empty_series(fitted_log):
        fig.add_trace(go.Scatter(
            x=list(fitted_log.index), y=list(fitted_log.values),
            mode="lines", name="In-sample fit",
            line=dict(color="#5b9bd5", width=1.5),
            opacity=0.75,
        ))
    if not _empty_series(forecast_log):
        fig.add_trace(go.Scatter(
            x=list(forecast_log.index), y=list(forecast_log.values),
            mode="lines+markers", name="Forecast (log)",
            line=dict(color="#ff7f0e", width=2, dash="dash"),
            marker=dict(size=7),
        ))
    fig.update_layout(
        title=title,
        xaxis_title="Year",
        yaxis_title="log(Fisher Price Index)",
        template="plotly_white",
        hovermode="x unified",
        height=480,
    )
    return fig


def plot_horse_race(
    train_y_log: pd.Series,
    test_y_log: pd.Series,
    outputs,  # list[ModelOutput]
    title: str,
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(train_y_log.index), y=list(train_y_log.values),
        mode="lines", name="Train (actual)",
        line=dict(color=_MODEL_COLORS["Actual"], width=2),
    ))
    if not _empty_series(test_y_log):
        fig.add_trace(go.Scatter(
            x=list(test_y_log.index), y=list(test_y_log.values),
            mode="lines+markers", name="Test (actual)",
            line=dict(color=_MODEL_COLORS["Actual"], width=2, dash="dot"),
            marker=dict(size=6),
        ))
    for out in outputs:
        color = _MODEL_COLORS.get(out.method, "#888")
        if not _empty_series(out.fitted_log):
            fig.add_trace(go.Scatter(
                x=list(out.fitted_log.index), y=list(out.fitted_log.values),
                mode="lines", name=f"{out.method} (fit)",
                line=dict(color=color, width=1), opacity=0.5,
                legendgroup=out.method, showlegend=False,
            ))
        if not _empty_series(out.forecast_log):
            fig.add_trace(go.Scatter(
                x=list(out.forecast_log.index), y=list(out.forecast_log.values),
                mode="lines+markers", name=out.method,
                line=dict(color=color, width=2, dash="dash"),
                marker=dict(size=7), legendgroup=out.method,
            ))
    fig.update_layout(
        title=title,
        xaxis_title="Year",
        yaxis_title="log(Fisher Price Index)",
        template="plotly_white",
        hovermode="x unified",
        height=520,
    )
    return fig


def plot_long_forecast(
    full_history_log: pd.Series,
    projections: dict[str, pd.Series],
    title: str,
) -> go.Figure:
    """History + one dashed projection line per model (10-year true forecast)."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(full_history_log.index), y=list(full_history_log.values),
        mode="lines", name="History (actual)",
        line=dict(color=_MODEL_COLORS["Actual"], width=2),
    ))
    if len(full_history_log) > 0:
        last_x = full_history_log.index[-1]
        fig.add_shape(
            type="line", x0=last_x, x1=last_x, y0=0, y1=1,
            yref="paper", line=dict(color="#999", width=1, dash="dot"),
        )
        fig.add_annotation(
            x=last_x, y=1.02, yref="paper",
            text=f"end of history ({last_x.year})",
            showarrow=False, font=dict(size=10, color="#666"),
        )
    for name, fc in projections.items():
        if _empty_series(fc):
            continue
        color = _MODEL_COLORS.get(name, "#888")
        fig.add_trace(go.Scatter(
            x=list(fc.index), y=list(fc.values),
            mode="lines+markers", name=name,
            line=dict(color=color, width=2, dash="dash"),
            marker=dict(size=7),
        ))
    fig.update_layout(
        title=title,
        xaxis_title="Year",
        yaxis_title="log(Fisher Price Index)",
        template="plotly_white",
        hovermode="x unified",
        height=500,
    )
    return fig
