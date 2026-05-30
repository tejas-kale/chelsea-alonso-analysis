"""Live FBref/SoFIFA → processed-schema mapping.

The functions here translate raw, *flattened* soccerdata frames (as written by
:mod:`src.collect`) into the tidy per-club tables the dashboard consumes. Three
realities from live FBref data drive the design:

1. Seasons come back as 4-digit codes (``"2324"``) and teams as short names
   (``"Leverkusen"``); both are normalised to display form here.
2. Column names are group-prefixed after flattening (``"Performance_Int"``,
   ``"Total_Att"``, ``"Carries_PrgDist"``). We resolve them through *alias
   lists* rather than hardcoding one spelling, so minor FBref naming drift does
   not silently zero-out a metric.
3. Modern FBref no longer publishes the StatsBomb "Pressures" / pitch-zone
   columns the original PPDA formula assumed. Pressing therefore falls back to
   the defensive-actions proxy (``Fls + Int + TklW``) used in the project
   notebook; the pressure-derived fields are left as ``NaN`` and logged.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.config import FBREF_TO_DISPLAY, ROLLING_WINDOW
from src.metrics import add_rolling, compute_buildup_metrics

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Season / team normalisation (verified against real soccerdata output)
# --------------------------------------------------------------------------- #
def fbref_season_to_display(season: str) -> str:
    """Convert FBref's season code to ``YYYY-YYYY`` display form.

    ``"2324"`` -> ``"2023-2024"``, ``"2021"`` -> ``"2020-2021"``. Strings already
    in display form (containing ``-``) are returned unchanged.
    """
    s = str(season)
    if "-" in s:
        return s
    if len(s) == 4 and s.isdigit():
        start = int(s[:2])
        end = int(s[2:])
        century = 1900 if start >= 90 else 2000
        end_century = 1900 if end >= 90 else 2000
        return f"{century + start}-{end_century + end}"
    return s


def normalise_team(team: str) -> str:
    """Map an FBref short/opponent team name to its canonical display name."""
    name = str(team).strip()
    if name.lower().startswith("vs "):
        name = name[3:].strip()
    if name in FBREF_TO_DISPLAY:
        return FBREF_TO_DISPLAY[name]
    # Fall back to substring match (e.g. "Bayer 04 Leverkusen" -> Bayer Leverkusen).
    for fbref_name, display in FBREF_TO_DISPLAY.items():
        if fbref_name.lower() in name.lower():
            return display
    return name


# --------------------------------------------------------------------------- #
# Column alias resolution
# --------------------------------------------------------------------------- #
def resolve_column(df: pd.DataFrame, aliases: list[str]) -> pd.Series | None:
    """Return the first column in ``df`` matching any alias, else ``None``.

    Matching tries, in order: exact name, case-insensitive exact, then
    case-insensitive *suffix* match (so ``"Int"`` resolves ``"Performance_Int"``).
    """
    cols = list(df.columns)
    lower = {c.lower(): c for c in cols}
    for alias in aliases:
        if alias in df.columns:
            return df[alias]
        if alias.lower() in lower:
            return df[lower[alias.lower()]]
    for alias in aliases:
        al = alias.lower()
        for c in cols:
            cl = c.lower()
            if cl == al or cl.endswith("_" + al) or cl.endswith(al):
                return df[c]
    return None


def rename_by_aliases(df: pd.DataFrame, mapping: dict[str, list[str]]) -> pd.DataFrame:
    """Build a new frame whose columns are the canonical keys of ``mapping``.

    Each key's value is the first alias resolved in ``df``; unresolved keys are
    omitted (callers/metrics treat them as missing and degrade to ``NaN``).
    """
    out = {}
    for canonical, aliases in mapping.items():
        series = resolve_column(df, aliases)
        if series is not None:
            out[canonical] = series.reset_index(drop=True)
    return pd.DataFrame(out)


# Canonical metric-input name -> candidate flattened FBref column names.
PASSING_ALIASES: dict[str, list[str]] = {
    "Att": ["Total_Att", "Att"],
    "Cmp": ["Total_Cmp", "Cmp"],
    "Long_Att": ["Long_Att"],
    "Short_Cmp": ["Short_Cmp"],
    "Med_Cmp": ["Medium_Cmp", "Med_Cmp"],
    "Prog": ["PrgP", "Prog", "Progression_PrgP"],
    "1/3": ["1/3", "Final_Third"],
}
POSSESSION_ALIASES: dict[str, list[str]] = {
    "Carries_PrgDist": ["Carries_PrgDist"],
    "Touches": ["Touches_Touches", "Touches"],
    "Mis": ["Carries_Mis", "Mis"],
    "Dis": ["Carries_Dis", "Dis"],
}
STANDARD_ALIASES: dict[str, list[str]] = {
    "Poss": ["Poss"],
    "xG": ["Expected_xG", "xG"],
}
MISC_ALIASES: dict[str, list[str]] = {
    "Fls": ["Performance_Fls", "Fls"],
    "Int": ["Performance_Int", "Int"],
    "TklW": ["Performance_TklW", "TklW"],
    "Recov": ["Performance_Recov", "Recov"],
}
GSC_ALIASES: dict[str, list[str]] = {
    "SCA": ["SCA_SCA", "SCA"],
    "PassDead_SCA": ["SCA Types_PassDead", "SCA_PassDead", "PassDead"],
    "GCA": ["GCA_GCA", "GCA"],
    "PassDead_GCA": ["GCA Types_PassDead", "GCA_PassDead"],
}
PASS_TYPES_ALIASES: dict[str, list[str]] = {
    "CK": ["Pass Types_CK", "Corner Kicks_In", "CK"],
    "FK": ["Pass Types_FK", "FK"],
}

# Common per-match metadata columns.
_DATE_ALIASES = ["date", "Date"]
_OPP_ALIASES = ["opponent", "Opponent"]
_SEASON_ALIASES = ["season", "Season"]
_TEAM_ALIASES = ["team", "Team", "squad", "Squad"]


def _meta(df: pd.DataFrame, club: str | None) -> dict:
    """Extract date / season / team metadata columns, with sensible fallbacks."""
    n = len(df)
    date = resolve_column(df, _DATE_ALIASES)
    season = resolve_column(df, _SEASON_ALIASES)
    team = resolve_column(df, _TEAM_ALIASES)
    meta = {}
    if date is not None:
        meta["date"] = pd.to_datetime(date.reset_index(drop=True), errors="coerce")
    if season is not None:
        meta["season"] = season.reset_index(drop=True).map(fbref_season_to_display)
    if team is not None:
        meta["club"] = team.reset_index(drop=True).map(normalise_team)
    elif club is not None:
        meta["club"] = pd.Series([club] * n)
    return meta


# --------------------------------------------------------------------------- #
# Builders: match-level
# --------------------------------------------------------------------------- #
def build_pressing(misc_match_df: pd.DataFrame, club: str | None = None) -> pd.DataFrame:
    """Per-match pressing proxy from the misc match table.

    Real FBref lacks pressure/zone data, so this populates ``counter_press_proxy``
    (recoveries p90) and ``def_actions_p90`` (Fls+Int+TklW); the pressure-derived
    fields (``ppda``, ``press_success_pct``, zone shares) are emitted as ``NaN``.
    """
    if misc_match_df is None or misc_match_df.empty:
        return pd.DataFrame()
    meta = _meta(misc_match_df, club)
    vals = rename_by_aliases(misc_match_df, MISC_ALIASES)
    if vals.empty:
        return pd.DataFrame()
    df = pd.DataFrame(meta)
    fls = pd.to_numeric(vals.get("Fls", 0), errors="coerce").fillna(0)
    intc = pd.to_numeric(vals.get("Int", 0), errors="coerce").fillna(0)
    tklw = pd.to_numeric(vals.get("TklW", 0), errors="coerce").fillna(0)
    df["def_actions_p90"] = fls + intc + tklw
    recov = vals.get("Recov")
    df["counter_press_proxy"] = (
        pd.to_numeric(recov, errors="coerce") / 90.0 if recov is not None else np.nan
    )
    # Pressure-derived metrics are unavailable from current FBref.
    for col in ["ppda", "press_success_pct", "att3rd_press_share",
                "mid3rd_press_share", "def3rd_press_share"]:
        df[col] = np.nan
    logger.info("build_pressing: %d matches (PPDA/press-success unavailable from FBref).", len(df))
    df = add_rolling(df, ["def_actions_p90", "counter_press_proxy"], group_col="club")
    return df


def build_buildup(
    passing_match_df: pd.DataFrame,
    possession_match_df: pd.DataFrame,
    standard_match_df: pd.DataFrame,
    club: str | None = None,
) -> pd.DataFrame:
    """Per-match build-up metrics, renaming FBref columns then reusing metrics."""
    frames = [f for f in (passing_match_df, possession_match_df, standard_match_df)
              if f is not None and not f.empty]
    if not frames:
        return pd.DataFrame()

    meta = _meta(frames[0], club)
    pass_in = rename_by_aliases(passing_match_df, PASSING_ALIASES) \
        if passing_match_df is not None else pd.DataFrame()
    poss_in = rename_by_aliases(possession_match_df, POSSESSION_ALIASES) \
        if possession_match_df is not None else pd.DataFrame()
    std_in = rename_by_aliases(standard_match_df, STANDARD_ALIASES) \
        if standard_match_df is not None else pd.DataFrame()

    # Attach metadata + a per-match minutes column (90 by default) so metrics' p90 works.
    for frame in (pass_in, poss_in, std_in):
        if not frame.empty:
            for k, v in meta.items():
                frame[k] = v.values[: len(frame)] if hasattr(v, "values") else v
            frame["Min"] = 90
    # compute_buildup_metrics keys on date/match_id/team — provide team alias.
    for frame in (pass_in, poss_in, std_in):
        if not frame.empty and "club" in frame.columns:
            frame["team"] = frame["club"]
            frame["match_id"] = range(len(frame))

    out = compute_buildup_metrics(pass_in, poss_in, std_in)
    if out.empty:
        return out
    if "team" in out.columns and "club" not in out.columns:
        out = out.rename(columns={"team": "club"})
    return out


# --------------------------------------------------------------------------- #
# Builders: season-level
# --------------------------------------------------------------------------- #
def build_set_pieces(
    gsc_season_df: pd.DataFrame,
    pass_types_season_df: pd.DataFrame,
    club: str | None = None,
) -> pd.DataFrame:
    """Per-season set-piece shot/goal creation share and corner/FK volume."""
    frames = [f for f in (gsc_season_df, pass_types_season_df) if f is not None and not f.empty]
    if not frames:
        return pd.DataFrame()
    meta = _meta(frames[0], club)
    gsc = rename_by_aliases(gsc_season_df, GSC_ALIASES) if gsc_season_df is not None else pd.DataFrame()
    pts = rename_by_aliases(pass_types_season_df, PASS_TYPES_ALIASES) \
        if pass_types_season_df is not None else pd.DataFrame()

    df = pd.DataFrame(meta)
    n = len(df) if not df.empty else len(frames[0])
    df = df.reset_index(drop=True)
    if not gsc.empty:
        sca = pd.to_numeric(gsc.get("SCA"), errors="coerce")
        gca = pd.to_numeric(gsc.get("GCA"), errors="coerce")
        df["set_piece_sca_pct"] = pd.to_numeric(gsc.get("PassDead_SCA"), errors="coerce") / sca * 100
        df["set_piece_gca_pct"] = pd.to_numeric(gsc.get("PassDead_GCA"), errors="coerce") / gca * 100
    if not pts.empty:
        # Per-match volume needs games played; approximate via 34/38 not known here,
        # so emit season totals which the chart still renders meaningfully.
        df["corners_per_match"] = pd.to_numeric(pts.get("CK"), errors="coerce")
        df["fk_per_match"] = pd.to_numeric(pts.get("FK"), errors="coerce")
    return df


def build_player_fits(sofifa_df: pd.DataFrame) -> pd.DataFrame:
    """Score role fits from a raw SoFIFA frame, aliasing attribute column names."""
    from src.player import compute_all_fits

    if sofifa_df is None or sofifa_df.empty:
        return pd.DataFrame()
    df = sofifa_df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    # Provide aliases for the few role attributes SoFIFA names differently.
    if "pace" not in df.columns:
        for cand in ("sprint_speed", "acceleration", "movement_sprint_speed"):
            if cand in df.columns:
                df["pace"] = df[cand]
                break
    if "off_the_ball" not in df.columns and "positioning" in df.columns:
        df["off_the_ball"] = df["positioning"]
    if "defensive_awareness" not in df.columns:
        for cand in ("marking", "defending_marking_awareness", "interceptions"):
            if cand in df.columns:
                df["defensive_awareness"] = df[cand]
                break
    if "player" not in df.columns:
        for cand in ("short_name", "long_name", "name"):
            if cand in df.columns:
                df["player"] = df[cand]
                break
    return compute_all_fits(df)
