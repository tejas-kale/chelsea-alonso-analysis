"""Squad health: settled-XI stability, minutes load and availability."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from src.dashboard_ui import apply_filters, empty_data_notice, page_header, sidebar_filters
from src.viz import load_processed, timeseries_chart

st.set_page_config(page_title="Squad Health", page_icon="⚽", layout="wide")
page_header("Squad Health", "Alonso prizes a settled XI. Can Chelsea stay fit and stop rotating?")

filters = sidebar_filters()
matches = load_processed("squad_health_matches")
players = load_processed("squad_health_players")

if matches.empty and players.empty:
    empty_data_notice("squad_health")
    st.stop()

if not matches.empty:
    view = apply_filters(matches, filters)
    st.plotly_chart(
        timeseries_chart(view, "settled_xi_index", "settled_xi_index_roll5",
                         title="Settled-XI index (rolling)", y_title="Index (0–1)",
                         benchmark_key="settled_xi_index"),
        use_container_width=True,
    )

if not players.empty:
    st.subheader("Player availability")
    pv = players.sort_values("available_pct")

    def _avail_color(pct: float) -> str:
        if pct < 60:
            return "#f87171"   # red
        if pct < 80:
            return "#fbbf24"   # amber
        return "#4ade80"       # green

    fig = go.Figure(go.Scatter(
        x=pv["available_pct"], y=pv["player"], mode="markers",
        marker=dict(size=13, color=[_avail_color(p) for p in pv["available_pct"]]),
    ))
    fig.add_vline(x=60, line=dict(color="#f87171", dash="dot"))
    fig.add_vline(x=80, line=dict(color="#fbbf24", dash="dot"))
    fig.update_layout(template="plotly_dark", height=480, xaxis_title="Available %",
                      title="Availability % (red <60, amber 60–80, green >80)",
                      margin=dict(t=50, b=40, l=120, r=20))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Minutes load — top 15 by minutes")
    top = players.sort_values("minutes", ascending=False).head(15)
    bar = go.Figure(go.Bar(x=top["player"], y=top["minutes"], marker_color="#5d9fe8"))
    bar.update_layout(template="plotly_dark", height=420, yaxis_title="Minutes",
                      margin=dict(t=30, b=80, l=40, r=20))
    st.plotly_chart(bar, use_container_width=True)

    st.subheader("Key-player availability")
    key = ["Reece James", "Cole Palmer", "Levi Colwill", "Romeo Lavia"]
    for name in key:
        row = players[players["player"] == name]
        pct = float(row["available_pct"].iloc[0]) if not row.empty else 0.0
        st.write(f"**{name}**")
        st.progress(min(pct / 100, 1.0), text=f"{pct:.0f}% available")
