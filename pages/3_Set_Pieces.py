"""Set-piece threat: shot/goal creation, corners, dead-ball xG."""
from __future__ import annotations

import streamlit as st

from src.dashboard_ui import apply_filters, empty_data_notice, page_header, sidebar_filters
from src.viz import grouped_bar_chart, load_processed

st.set_page_config(page_title="Set Pieces", page_icon="⚽", layout="wide")
page_header("Set Pieces", "Dead-ball routines were a Leverkusen super-power. Can Chelsea match it?")

filters = sidebar_filters()
df = load_processed("set_pieces")
if df.empty:
    empty_data_notice("set_pieces")
    st.stop()

view = apply_filters(df, filters)

st.plotly_chart(
    grouped_bar_chart(view, "season", ["set_piece_sca_pct"], color_col="club",
                      title="Set-piece SCA % per season", y_title="% of shot-creating actions"),
    use_container_width=True,
)
st.plotly_chart(
    grouped_bar_chart(view, "season", ["set_piece_gca_pct"], color_col="club",
                      title="Set-piece GCA % per season", y_title="% of goal-creating actions",
                      benchmark_key="set_piece_goal_pct"),
    use_container_width=True,
)
st.plotly_chart(
    grouped_bar_chart(view, "season", ["corners_per_match"], color_col="club",
                      title="Corners per match", y_title="Corners / match"),
    use_container_width=True,
)
if "set_piece_xg" in view.columns:
    st.plotly_chart(
        grouped_bar_chart(view, "season", ["set_piece_xg"], color_col="club",
                          title="xG from set pieces per season", y_title="Set-piece xG / match"),
        use_container_width=True,
    )
