"""Build-up & ball progression under Alonso."""
from __future__ import annotations

import streamlit as st

from src.dashboard_ui import apply_filters, empty_data_notice, page_header, sidebar_filters
from src.viz import load_processed, timeseries_chart

st.set_page_config(page_title="Build-up", page_icon="⚽", layout="wide")
page_header("Build-up", "Long balls down, possession and progression up — the Alonso shift.")

filters = sidebar_filters()
df = load_processed("buildup")
if df.empty:
    empty_data_notice("buildup")
    st.stop()

view = apply_filters(df, filters)

st.plotly_chart(
    timeseries_chart(view, "long_ball_pct", "long_ball_pct_roll5",
                     title="Long-ball % (rolling) — should fall under Alonso",
                     y_title="% long passes", benchmark_key="long_ball_pct"),
    use_container_width=True,
)
st.plotly_chart(
    timeseries_chart(view, "prog_passes_p90", "prog_passes_p90_roll5",
                     title="Progressive passes p90 (rolling)", y_title="Prog passes / 90",
                     benchmark_key="prog_passes_p90"),
    use_container_width=True,
)
st.plotly_chart(
    timeseries_chart(view, "possession_pct", "possession_pct_roll5",
                     title="Possession % (rolling)", y_title="Possession %",
                     benchmark_key="possession_pct"),
    use_container_width=True,
)
st.plotly_chart(
    timeseries_chart(view, "short_med_pass_pct", "short_med_pass_pct_roll5",
                     title="Short + medium pass % (rolling)", y_title="% short/med passes"),
    use_container_width=True,
)
st.plotly_chart(
    timeseries_chart(view, "ball_retention", "ball_retention_roll5",
                     title="Ball-retention index (rolling)", y_title="Retention (0–1)"),
    use_container_width=True,
)
