"""Xabi Alonso at Chelsea — Tactical Analytics dashboard (landing page).

Run with::

    streamlit run app.py
"""
from __future__ import annotations

import datetime as dt

import streamlit as st

from src.config import LEV_2324_BENCHMARKS
from src.dashboard_ui import apply_filters, sidebar_filters
from src.viz import load_processed

st.set_page_config(
    page_title="Alonso @ Chelsea — Tactical Analytics",
    page_icon="⚽",
    layout="wide",
)

st.title("Xabi Alonso at Chelsea — Tactical Analytics")
st.caption(
    "How Alonso's 3-box-3 system reshapes a club's underlying numbers — "
    "Leverkusen (2020–25) → Real Madrid (2025–26) → Chelsea (2026– )."
)

filters = sidebar_filters()

# --------------------------------------------------------------------------- #
# KPI cards
# --------------------------------------------------------------------------- #
pressing = load_processed("pressing")
buildup = load_processed("buildup")


def _current_chelsea(df, col):
    if df.empty or "club" not in df.columns or col not in df.columns:
        return None
    cfc = df[df["club"] == "Chelsea"].sort_values("date")
    return cfc[col].dropna().iloc[-1] if not cfc[col].dropna().empty else None


cfc_ppda = _current_chelsea(pressing, "ppda")
cfc_poss = _current_chelsea(buildup, "possession_pct")

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Leverkusen 23-24", "52W–1L", help="The unbeaten Bundesliga title season")
c2.metric("Lev PPDA 23-24", f"{LEV_2324_BENCHMARKS['ppda']:.1f}", help="Benchmark target")
c3.metric(
    "Chelsea PPDA (latest)",
    f"{cfc_ppda:.1f}" if cfc_ppda is not None else "—",
    delta=f"{cfc_ppda - LEV_2324_BENCHMARKS['ppda']:+.1f} vs Lev" if cfc_ppda else None,
    delta_color="inverse",
)
c4.metric(
    "Chelsea possession (latest)",
    f"{cfc_poss:.0f}%" if cfc_poss is not None else "—",
    delta=f"{cfc_poss - LEV_2324_BENCHMARKS['possession_pct']:+.0f} vs Lev" if cfc_poss else None,
)
c5.metric("Seasons tracked", "7")
c6.metric("Data freshness", dt.date.today().isoformat())

st.divider()

# --------------------------------------------------------------------------- #
# Formation diagram
# --------------------------------------------------------------------------- #
left, right = st.columns([3, 2])
with left:
    st.subheader("In-possession shape: 3-box-3")
    st.code(
        """
                          Jackson / J.Pedro
                              (ST)

         Cucurella                              Gusto
          (LWB)            Palmer               (RWB)
                           (No.10)

                   Caicedo        Enzo
                   (DM press)    (DM pass)

              Colwill      Fofana      James/CB
               (LCB)        (CB)        (RCB)

                          Sanchez (GK)
        """,
        language="text",
    )
    st.caption(
        "Alonso's build-up morphs a back-three into a 3-box-3: inverted/advanced "
        "wing-backs, a double pivot, and a free No.10 between the lines."
    )

with right:
    st.subheader("Leverkusen 23-24 benchmarks")
    bm = LEV_2324_BENCHMARKS
    st.write(
        f"""
        | Metric | Target |
        |---|---|
        | PPDA | {bm['ppda']} |
        | Press success % | {bm['press_success_pct']} |
        | Long-ball % | {bm['long_ball_pct']} |
        | Prog. passes p90 | {bm['prog_passes_p90']} |
        | Possession % | {bm['possession_pct']} |
        | Set-piece goal % | {bm['set_piece_goal_pct']} |
        | WB combined G+A | {bm['wb_combined_ga']} |
        | Settled XI index | {bm['settled_xi_index']} |
        """
    )

st.divider()
st.subheader("Active selection")
sel = apply_filters(pressing, filters)
if sel.empty:
    st.info("No data in the current selection. Adjust the sidebar filters.")
else:
    st.write(
        f"Showing **{', '.join(filters.clubs) or 'no clubs'}** · "
        f"{sel['date'].min():%Y-%m} → {sel['date'].max():%Y-%m} · "
        f"{len(sel)} matches."
    )
st.caption("Use the pages in the sidebar to explore Pressing, Build-up, Set Pieces, "
           "Wing-backs, Alonso DNA, Squad Health and Player Roles.")
