"""Wing-back output and the Grimaldo/Frimpong-style asymmetry."""
from __future__ import annotations

import streamlit as st

from src.config import LEV_2324_BENCHMARKS
from src.dashboard_ui import apply_filters, empty_data_notice, page_header, sidebar_filters
from src.viz import grouped_bar_chart, load_processed, scatter_chart, timeseries_chart

st.set_page_config(page_title="Wing-backs", page_icon="⚽", layout="wide")
page_header("Wing-backs", "Alonso's wing-backs are the engine: a creator left, a goal threat right.")

filters = sidebar_filters()
team = load_processed("wing_backs_team")
players = load_processed("wing_backs_players")
if team.empty:
    empty_data_notice("wing_backs_team")
    st.stop()

team_view = apply_filters(team, filters)

st.plotly_chart(
    grouped_bar_chart(team_view, "season", ["lwb_prog_passes_p90", "rwb_ga_p90"],
                      title="LWB progressive passes p90 vs RWB G+A p90",
                      y_title="per 90"),
    use_container_width=True,
)
st.plotly_chart(
    grouped_bar_chart(team_view, "season", ["wb_combined_ga"], color_col="club",
                      title="Combined wing-back G+A per season",
                      y_title="Goals + assists", benchmark_key="wb_combined_ga"),
    use_container_width=True,
)
st.caption(f"Gold line = Leverkusen 23-24 benchmark ({LEV_2324_BENCHMARKS['wb_combined_ga']} combined G+A).")

st.plotly_chart(
    timeseries_chart(team_view, "asymmetry_index", title="Wing-back asymmetry index over time",
                     y_title="LWB prog passes / RWB G+A", show_events=True),
    use_container_width=True,
)

if not players.empty:
    pv = apply_filters(players, filters)
    st.plotly_chart(
        scatter_chart(pv, "prog_passes_p90", "xag_p90", label_col="player", color_col="club",
                      title="Wing-backs: progressive passes p90 vs xAG p90",
                      x_title="Prog passes / 90", y_title="xAG / 90"),
        use_container_width=True,
    )
