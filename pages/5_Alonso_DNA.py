"""Alonso 'DNA' fingerprint — the proxy markers of the 3-box-3 system."""
from __future__ import annotations

import streamlit as st

from src.dashboard_ui import apply_filters, empty_data_notice, page_header, sidebar_filters
from src.viz import grouped_bar_chart, load_processed, radar_chart

st.set_page_config(page_title="Alonso DNA", page_icon="⚽", layout="wide")
page_header("Alonso DNA", "Five tactical fingerprints: does Chelsea's shape match the Leverkusen blueprint?")

filters = sidebar_filters()
df = load_processed("alonso_dna")
if df.empty:
    empty_data_notice("alonso_dna")
    st.stop()

view = apply_filters(df, filters)

st.plotly_chart(
    grouped_bar_chart(view, "season", ["dm_prog_passes"], color_col="club",
                      title="DM progressive passes p90 (Xhaka role)", y_title="per 90"),
    use_container_width=True,
)
st.plotly_chart(
    grouped_bar_chart(view, "season", ["no10_prog_carries"], color_col="club",
                      title="No.10 progressive carries p90 (Wirtz / Palmer role)", y_title="per 90"),
    use_container_width=True,
)
st.plotly_chart(
    grouped_bar_chart(view, "season", ["striker_mid_touch_pct"], color_col="club",
                      title="Striker mid-third touch % (drop-deep tendency)", y_title="% of touches"),
    use_container_width=True,
)

# Radar: Leverkusen 23-24 vs latest Chelsea on five normalised axes.
st.subheader("DNA fingerprint radar")
axes = ["Pressing", "Build-up", "WB output", "DM creation", "System stability"]


def _norm_row(row) -> list[float]:
    import numpy as np
    return [
        float(np.clip((11 - 7) / 6, 0, 1)),  # placeholder pressing proxy
        float(np.clip(row.get("no10_prog_carries", 0) / 7, 0, 1)),
        float(np.clip(row.get("asymmetry_index", 0) / 30, 0, 1)),
        float(np.clip(row.get("dm_prog_passes", 0) / 16, 0, 1)),
        float(np.clip(row.get("settled_xi_index", 0), 0, 1)),
    ]


series = {}
lev = df[(df["club"] == "Bayer Leverkusen") & (df["season"] == "2023-2024")]
if not lev.empty:
    series["Bayer Leverkusen"] = _norm_row(lev.iloc[0])
cfc = df[df["club"] == "Chelsea"].sort_values("season")
if not cfc.empty:
    series["Chelsea"] = _norm_row(cfc.iloc[-1])

if series:
    st.plotly_chart(radar_chart(axes, series, title="Lev 23-24 vs latest Chelsea"),
                    use_container_width=True)
else:
    st.info("Need both Leverkusen 23-24 and Chelsea data for the radar comparison.")
