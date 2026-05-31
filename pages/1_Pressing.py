"""Pressing intensity, success and zone distribution."""
from __future__ import annotations

import streamlit as st

from src.dashboard_ui import apply_filters, empty_data_notice, page_header, sidebar_filters
from src.viz import load_processed, stacked_bar_chart, timeseries_chart

st.set_page_config(page_title="Pressing", page_icon="⚽", layout="wide")
page_header("Pressing", "PPDA, press success and where Alonso's sides win the ball back.")

filters = sidebar_filters()
df = load_processed("pressing")
if df.empty:
    empty_data_notice("pressing")
    st.stop()

view = apply_filters(df, filters)

st.info(
    "Leverkusen 23-24 PPDA: 7.5. Chelsea pre-Alonso: ~10.2. "
    "Target: approach 8.0 by matchweek 15."
)

st.plotly_chart(
    timeseries_chart(view, "ppda", "rolling_ppda_5", title="PPDA (rolling 5-match)",
                     y_title="PPDA (lower = more intense)", benchmark_key="ppda"),
    use_container_width=True,
)
st.plotly_chart(
    timeseries_chart(view, "press_success_pct", "press_success_pct_roll5",
                     title="Press success % (rolling 5-match)", y_title="% pressures won",
                     benchmark_key="press_success_pct"),
    use_container_width=True,
)

# Press-zone split per season (stacked).
zone = (
    view.groupby("season")[["att3rd_press_share", "mid3rd_press_share", "def3rd_press_share"]]
    .mean().reset_index()
) if not view.empty else view
st.plotly_chart(
    stacked_bar_chart(zone, "season",
                      ["att3rd_press_share", "mid3rd_press_share", "def3rd_press_share"],
                      title="Press-zone split per season", y_title="% of pressures"),
    use_container_width=True,
)

st.plotly_chart(
    timeseries_chart(view, "counter_press_proxy", "counter_press_proxy_roll5",
                     title="Counter-press proxy — ball recoveries p90 (rolling)",
                     y_title="Recoveries / 90"),
    use_container_width=True,
)

# Shown only when live data is loaded. PPDA comes from Understat (FBref no longer
# publishes the StatsBomb pressure columns); the defensive-actions proxy
# (Fls + Int + TklW per 90) is an additional FBref-derived pressing view.
if "def_actions_p90" in view.columns and view["def_actions_p90"].notna().any():
    st.caption(
        "ℹ️ Live data detected. PPDA above is sourced from Understat; FBref "
        "press-success / zone splits remain unavailable, so the "
        "defensive-actions proxy below stands in for press intensity."
    )
    st.plotly_chart(
        timeseries_chart(view, "def_actions_p90", "def_actions_p90_roll5",
                         title="Defensive actions p90 — Fls + Int + TklW (rolling)",
                         y_title="Defensive actions / 90"),
        use_container_width=True,
    )
