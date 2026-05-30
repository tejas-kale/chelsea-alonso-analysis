"""Streamlit UI helpers shared across dashboard pages.

Kept separate from :mod:`src.viz` (which is Streamlit-free) so the chart
factories remain importable in plain Python / tests.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import pandas as pd
import streamlit as st

LEVERKUSEN = "Bayer Leverkusen"
CHELSEA = "Chelsea"
REAL_MADRID = "Real Madrid"

_DATE_MIN = dt.date(2020, 8, 1)
_DATE_MAX = dt.date(2027, 6, 30)


@dataclass
class Filters:
    show_lev: bool
    show_cfc: bool
    show_rm: bool
    date_range: tuple[dt.date, dt.date]

    @property
    def clubs(self) -> list[str]:
        out = []
        if self.show_lev:
            out.append(LEVERKUSEN)
        if self.show_cfc:
            out.append(CHELSEA)
        if self.show_rm:
            out.append(REAL_MADRID)
        return out


def sidebar_filters() -> Filters:
    """Render the shared sidebar controls and return the active selection."""
    st.sidebar.header("Filters")
    show_both = st.sidebar.radio(
        "Clubs to show",
        ["Both (Lev + CFC)", "Leverkusen only", "Chelsea only"],
        index=0,
    )
    show_lev = show_both in ("Both (Lev + CFC)", "Leverkusen only")
    show_cfc = show_both in ("Both (Lev + CFC)", "Chelsea only")
    show_rm = st.sidebar.toggle("Show Real Madrid (small sample)", value=False)

    date_range = st.sidebar.slider(
        "Date range",
        min_value=_DATE_MIN, max_value=_DATE_MAX,
        value=(_DATE_MIN, _DATE_MAX),
        format="YYYY-MM",
    )
    if show_rm:
        st.sidebar.warning("Real Madrid: 7 months only. Treat as indicative.")
    return Filters(show_lev, show_cfc, show_rm, date_range)


def apply_filters(df: pd.DataFrame, filters: Filters, club_col: str = "club") -> pd.DataFrame:
    """Filter a frame by the active club toggles and (if present) the date range."""
    if df.empty:
        return df
    out = df
    if club_col in out.columns:
        out = out[out[club_col].isin(filters.clubs)]
    if "date" in out.columns:
        start = pd.Timestamp(filters.date_range[0])
        end = pd.Timestamp(filters.date_range[1])
        out = out[(out["date"] >= start) & (out["date"] <= end)]
    return out


def page_header(title: str, subtitle: str = "") -> None:
    st.title(title)
    if subtitle:
        st.caption(subtitle)


def empty_data_notice(name: str) -> None:
    st.info(
        f"No processed **{name}** data found. Run `python -m src.sample_data` for a "
        "demo dataset, or `python -m src.collect` + `python -m src.process` for live data."
    )
