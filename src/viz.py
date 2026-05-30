"""Shared dashboard helpers: processed-data loading and Plotly chart factories.

Chart functions always return a ``plotly.graph_objects.Figure`` and accept the
data as a DataFrame, so they remain importable and testable outside Streamlit.
Loaders never raise: a missing/unreadable file yields an empty DataFrame.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from src.config import (
    CLUB_COLORS,
    LEV_2324_BENCHMARKS,
    MANAGER_EVENTS,
    PROCESSED_DIR,
)

logger = logging.getLogger(__name__)

DEFAULT_COLOR = "#9aa0a6"
BENCHMARK_COLOR = "#c9a84c"  # gold


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def load_processed(name: str, processed_dir: str | Path = PROCESSED_DIR) -> pd.DataFrame:
    """Load a processed parquet file by stem name, returning ``[]`` on any failure."""
    path = Path(processed_dir) / (name if name.endswith(".parquet") else f"{name}.parquet")
    if not path.exists():
        logger.info("Processed file not found: %s", path)
        return pd.DataFrame()
    try:
        df = pd.read_parquet(path)
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
        return df
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to read %s: %s", path, exc)
        return pd.DataFrame()


def club_color(club: str) -> str:
    return CLUB_COLORS.get(club, DEFAULT_COLOR)


# --------------------------------------------------------------------------- #
# Chart decorations (manager events + benchmark line)
# --------------------------------------------------------------------------- #
def _add_manager_events(fig: go.Figure) -> None:
    for event in MANAGER_EVENTS:
        fig.add_vline(
            x=pd.to_datetime(event["date"]),
            line=dict(color=event["color"], width=1.5, dash="dash"),
        )
        fig.add_annotation(
            x=pd.to_datetime(event["date"]),
            y=1.0, yref="paper",
            text=event["label"],
            showarrow=False,
            textangle=-90,
            font=dict(size=9, color=event["color"]),
            xanchor="left",
            yanchor="top",
        )


def _add_benchmark(fig: go.Figure, value: float | None, label: str = "Lev 23-24") -> None:
    if value is None:
        return
    fig.add_hline(
        y=value,
        line=dict(color=BENCHMARK_COLOR, width=1.5, dash="dash"),
        annotation_text=f"{label}: {value:g}",
        annotation_position="top left",
        annotation_font=dict(color=BENCHMARK_COLOR, size=10),
    )


# --------------------------------------------------------------------------- #
# Chart factories
# --------------------------------------------------------------------------- #
def timeseries_chart(
    df: pd.DataFrame,
    value_col: str,
    rolling_col: str | None = None,
    *,
    title: str = "",
    y_title: str = "",
    club_col: str = "club",
    benchmark_key: str | None = None,
    show_events: bool = True,
) -> go.Figure:
    """Rolling-MA line (primary) with faint per-match scatter behind it, per club.

    Adds dashed manager-event verticals and a gold benchmark horizontal where
    a ``benchmark_key`` is supplied. Robust to empty input — returns a figure
    that still shows the benchmark line so pages never render blank.
    """
    fig = go.Figure()
    benchmark = LEV_2324_BENCHMARKS.get(benchmark_key) if benchmark_key else None

    if not df.empty and value_col in df.columns and "date" in df.columns:
        clubs = df[club_col].dropna().unique() if club_col in df.columns else ["All"]
        for club in clubs:
            sub = df[df[club_col] == club] if club_col in df.columns else df
            sub = sub.sort_values("date")
            color = club_color(club)
            # Faint per-match scatter behind the line.
            fig.add_trace(go.Scatter(
                x=sub["date"], y=sub[value_col], mode="markers",
                name=f"{club} (match)", marker=dict(color=color, size=4, opacity=0.25),
                showlegend=False, hoverinfo="skip",
            ))
            # Primary rolling line.
            yline = sub[rolling_col] if rolling_col and rolling_col in sub.columns else sub[value_col]
            fig.add_trace(go.Scatter(
                x=sub["date"], y=yline, mode="lines",
                name=club, line=dict(color=color, width=2.5),
            ))
        if show_events:
            _add_manager_events(fig)

    _add_benchmark(fig, benchmark)
    fig.update_layout(
        title=title, yaxis_title=y_title, xaxis_title="Date",
        template="plotly_dark", height=420, hovermode="x unified",
        legend=dict(orientation="h", y=-0.2),
        margin=dict(t=50, b=40, l=40, r=20),
    )
    return fig


def grouped_bar_chart(
    df: pd.DataFrame,
    x_col: str,
    y_cols: list[str],
    *,
    title: str = "",
    y_title: str = "",
    benchmark_key: str | None = None,
    color_col: str | None = None,
) -> go.Figure:
    """Grouped bar chart for per-season comparisons."""
    fig = go.Figure()
    benchmark = LEV_2324_BENCHMARKS.get(benchmark_key) if benchmark_key else None
    if not df.empty and x_col in df.columns:
        if color_col and color_col in df.columns:
            for grp_val in df[color_col].dropna().unique():
                sub = df[df[color_col] == grp_val]
                for y in y_cols:
                    if y in sub.columns:
                        fig.add_trace(go.Bar(
                            x=sub[x_col], y=sub[y], name=f"{grp_val} · {y}",
                            marker_color=club_color(grp_val),
                        ))
        else:
            for y in y_cols:
                if y in df.columns:
                    fig.add_trace(go.Bar(x=df[x_col], y=df[y], name=y))
    _add_benchmark(fig, benchmark)
    fig.update_layout(
        title=title, yaxis_title=y_title, barmode="group",
        template="plotly_dark", height=420,
        legend=dict(orientation="h", y=-0.25),
        margin=dict(t=50, b=40, l=40, r=20),
    )
    return fig


def stacked_bar_chart(
    df: pd.DataFrame,
    x_col: str,
    y_cols: list[str],
    *,
    title: str = "",
    y_title: str = "",
) -> go.Figure:
    """Stacked bar chart (e.g. press-zone split per season)."""
    fig = go.Figure()
    if not df.empty and x_col in df.columns:
        for y in y_cols:
            if y in df.columns:
                fig.add_trace(go.Bar(x=df[x_col], y=df[y], name=y))
    fig.update_layout(
        title=title, yaxis_title=y_title, barmode="stack",
        template="plotly_dark", height=420,
        legend=dict(orientation="h", y=-0.25),
        margin=dict(t=50, b=40, l=40, r=20),
    )
    return fig


def radar_chart(
    categories: list[str],
    series: dict[str, list[float]],
    *,
    title: str = "",
) -> go.Figure:
    """Radar / spider chart. ``series`` maps a label -> values aligned to categories."""
    fig = go.Figure()
    for label, values in series.items():
        closed_cats = categories + categories[:1]
        closed_vals = list(values) + list(values)[:1]
        color = club_color(label)
        fig.add_trace(go.Scatterpolar(
            r=closed_vals, theta=closed_cats, fill="toself",
            name=label, line=dict(color=color),
        ))
    fig.update_layout(
        title=title, template="plotly_dark", height=460,
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        margin=dict(t=60, b=40),
    )
    return fig


def scatter_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    *,
    label_col: str | None = None,
    color_col: str | None = None,
    title: str = "",
    x_title: str = "",
    y_title: str = "",
) -> go.Figure:
    """Labelled scatter (e.g. fit score vs performance metric)."""
    fig = go.Figure()
    if not df.empty and x_col in df.columns and y_col in df.columns:
        text = df[label_col] if label_col and label_col in df.columns else None
        colors = (
            [club_color(c) for c in df[color_col]]
            if color_col and color_col in df.columns else DEFAULT_COLOR
        )
        fig.add_trace(go.Scatter(
            x=df[x_col], y=df[y_col], mode="markers+text",
            text=text, textposition="top center",
            marker=dict(size=10, color=colors),
            textfont=dict(size=9),
        ))
    fig.update_layout(
        title=title, xaxis_title=x_title or x_col, yaxis_title=y_title or y_col,
        template="plotly_dark", height=460, margin=dict(t=50, b=40, l=40, r=20),
    )
    return fig
