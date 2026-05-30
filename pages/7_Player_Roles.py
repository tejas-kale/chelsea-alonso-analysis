"""Player role-fit: FIFA-attribute scoring against Alonso-system roles."""
from __future__ import annotations

import streamlit as st

from src.dashboard_ui import empty_data_notice, page_header, sidebar_filters
from src.player import (
    COLUMN_TO_ROLE,
    LEV_TO_CHELSEA_MAP,
    ROLE_REQUIREMENTS,
    ROLE_TO_COLUMN,
)
from src.viz import load_processed, radar_chart, scatter_chart

st.set_page_config(page_title="Player Roles", page_icon="⚽", layout="wide")
page_header("Player Roles", "FIFA attribute fit for each Alonso-system role — who maps onto whom?")

sidebar_filters()  # shared sidebar (selection not used for the static role tables)
df = load_processed("player_fits")
if df.empty:
    empty_data_notice("player_fits")
    st.stop()

FIT_COLS = list(ROLE_TO_COLUMN.values())

# --------------------------------------------------------------------------- #
# Role fit scores table (colour-coded)
# --------------------------------------------------------------------------- #
st.subheader("Role fit scores")
name_col = "player" if "player" in df.columns else df.columns[0]
table = df[[name_col, "club", *FIT_COLS, "best_role"]].copy()
styler = (
    table.style
    .background_gradient(cmap="RdYlGn", subset=FIT_COLS, vmin=0.0, vmax=1.0)
    .format({c: "{:.2f}" for c in FIT_COLS})
)
st.dataframe(styler, use_container_width=True, height=560)

# --------------------------------------------------------------------------- #
# Per-role: top 3 candidates + radar vs requirement + fit-vs-performance scatter
# --------------------------------------------------------------------------- #
st.subheader("Top candidates per role")
role_choice = st.selectbox(
    "Choose a role",
    options=FIT_COLS,
    format_func=lambda c: COLUMN_TO_ROLE[c],
)
role_key = COLUMN_TO_ROLE[role_choice]
requirements = ROLE_REQUIREMENTS[role_key]
top3 = df.sort_values(role_choice, ascending=False).head(3)

col_a, col_b = st.columns(2)
with col_a:
    st.markdown(f"**Top 3 for {role_key}**")
    st.dataframe(
        top3[[name_col, "club", role_choice]].rename(columns={role_choice: "fit"}),
        use_container_width=True, hide_index=True,
    )

with col_b:
    attrs = list(requirements.keys())
    series = {"Requirement": [requirements[a] / 100.0 for a in attrs]}
    for _, row in top3.iterrows():
        series[row[name_col]] = [float(row.get(a, 0)) / 100.0 for a in attrs]
    st.plotly_chart(
        radar_chart([a.replace("_", " ") for a in attrs], series,
                    title=f"{role_key}: attribute fit vs requirement"),
        use_container_width=True,
    )

if "prog_passes_p90" in df.columns:
    st.plotly_chart(
        scatter_chart(df, role_choice, "prog_passes_p90", label_col=name_col, color_col="club",
                      title=f"{role_key}: FIFA fit vs progressive passes p90",
                      x_title="Fit score", y_title="Prog passes / 90"),
        use_container_width=True,
    )

# --------------------------------------------------------------------------- #
# Lev -> Chelsea mapping
# --------------------------------------------------------------------------- #
st.subheader("Leverkusen → Chelsea role mapping")
_RATING_EMOJI = {"green": "🟢 match", "amber": "🟡 partial", "red": "🔴 gap"}
for m in LEV_TO_CHELSEA_MAP:
    c1, c2, c3, c4 = st.columns([1.2, 2, 2, 1.3])
    c1.write(f"**{m['role']}**")
    c2.write(m["lev"])
    c3.write(m["chelsea"])
    c4.write(_RATING_EMOJI.get(m["rating"], m["rating"]))
