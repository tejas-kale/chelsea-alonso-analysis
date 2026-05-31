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
from src.metrics import (
    add_rolling,
    classify_position,
    compute_alonso_dna,
    compute_buildup_metrics,
    compute_player_availability,
    compute_squad_health,
    compute_wing_back_metrics,
)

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
# Understat -> real per-match PPDA
# --------------------------------------------------------------------------- #
UNDERSTAT_TEAM_ALIASES: dict[str, list[str]] = {
    "home_team": ["home_team", "home"],
    "away_team": ["away_team", "away"],
    "home_ppda": ["home_ppda"],
    "away_ppda": ["away_ppda"],
    "home_xg": ["home_xg"],
    "away_xg": ["away_xg"],
    "season": ["season"],
    "date": ["date"],
}


def build_ppda_understat(understat_df: pd.DataFrame) -> pd.DataFrame:
    """Per-club per-match PPDA from an Understat team-match frame.

    Understat returns one row per match with ``home_*``/``away_*`` columns;
    ``{side}_ppda`` is the pressing team's passes-allowed-per-defensive-action.
    This reshapes to one row per (club, match) with a real ``ppda`` column and
    a rolling 5-match mean, normalising team names to display form.
    """
    if understat_df is None or understat_df.empty:
        return pd.DataFrame()
    cols = rename_by_aliases(understat_df, UNDERSTAT_TEAM_ALIASES)
    if "home_ppda" not in cols.columns or "home_team" not in cols.columns:
        logger.warning("build_ppda_understat: missing ppda/team columns; skipping.")
        return pd.DataFrame()

    date = cols.get("date")
    season = cols.get("season")
    frames = []
    for side, opp in (("home", "away"), ("away", "home")):
        sub = pd.DataFrame({
            "club": cols[f"{side}_team"].map(normalise_team),
            "opponent": cols[f"{opp}_team"].map(normalise_team),
            "ppda": pd.to_numeric(cols[f"{side}_ppda"], errors="coerce"),
        })
        if date is not None:
            sub["date"] = pd.to_datetime(date, errors="coerce")
        if season is not None:
            sub["season"] = season.map(fbref_season_to_display)
        frames.append(sub)
    out = pd.concat(frames, ignore_index=True)
    if "date" in out.columns:
        out = out.sort_values("date").reset_index(drop=True)
    out = add_rolling(out, ["ppda"], group_col="club")
    out = out.rename(columns={"ppda_roll5": "rolling_ppda_5"})
    return out


def merge_pressing(
    proxy_df: pd.DataFrame,
    ppda_df: pd.DataFrame,
) -> pd.DataFrame:
    """Combine the FBref def-actions proxy with Understat PPDA on (club, date).

    Either input may be empty. When both exist they are merged on the nearest
    matching (club, date); PPDA columns fill the ``NaN`` placeholders the proxy
    builder emits.
    """
    if proxy_df is None or proxy_df.empty:
        return ppda_df if ppda_df is not None else pd.DataFrame()
    if ppda_df is None or ppda_df.empty:
        return proxy_df

    base = proxy_df.copy()
    add = ppda_df[["club", "date", "ppda", "rolling_ppda_5"]].copy()
    for frame in (base, add):
        if "date" in frame.columns:
            frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    base = base.drop(columns=[c for c in ("ppda", "rolling_ppda_5") if c in base.columns])
    merged = base.merge(add, on=["club", "date"], how="left")
    return merged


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


# --------------------------------------------------------------------------- #
# Player-season + lineup aliases
# --------------------------------------------------------------------------- #
PLAYER_STD_ALIASES: dict[str, list[str]] = {
    "Min": ["Playing Time_Min", "Min"],
    "Prog": ["Progression_PrgP", "PrgP", "Prog"],
    "PrgC": ["Progression_PrgC", "PrgC"],
    "Gls": ["Performance_Gls", "Gls"],
    "Ast": ["Performance_Ast", "Ast"],
    "xG": ["Expected_xG", "xG"],
    "xAG": ["Expected_xAG", "xAG"],
}


def _season_mid_date(season_display: str) -> "pd.Timestamp":
    """A representative mid-season date (mid-December of the start year)."""
    try:
        start = int(str(season_display)[:4])
        return pd.Timestamp(f"{start}-12-15")
    except (ValueError, TypeError):
        return pd.NaT


def _wb_side(position: str) -> str:
    """Left/right tag for a wing-back from its detailed position string."""
    p = str(position).upper()
    if p.startswith("R") or "RB" in p or "RWB" in p:
        return "R"
    return "L"


# --------------------------------------------------------------------------- #
# Lineups -> long format -> squad health
# --------------------------------------------------------------------------- #
def build_lineup_long(lineup_df: pd.DataFrame) -> pd.DataFrame:
    """Normalise a raw read_lineup frame to the long schema metrics expect.

    Output columns: ``date, match_id, team, player, started, minutes, position,
    season``. ``team`` is normalised to display form; ``date`` is parsed from the
    game string's ``YYYY-MM-DD`` prefix when no explicit date column exists.
    """
    if lineup_df is None or lineup_df.empty:
        return pd.DataFrame()
    match_id = resolve_column(lineup_df, ["game", "match_id", "game_id"])
    team = resolve_column(lineup_df, ["team", "squad", "Squad"])
    player = resolve_column(lineup_df, ["player", "Player"])
    started = resolve_column(lineup_df, ["is_starter", "started", "starter"])
    if any(c is None for c in (match_id, team, player, started)):
        logger.warning("build_lineup_long: missing required lineup columns; skipping.")
        return pd.DataFrame()

    out = pd.DataFrame()
    out["match_id"] = match_id.reset_index(drop=True).astype(str)
    out["team"] = team.reset_index(drop=True).map(normalise_team)
    out["player"] = player.reset_index(drop=True)
    out["started"] = started.reset_index(drop=True).fillna(False).astype(bool)

    minutes = resolve_column(lineup_df, ["minutes_played", "minutes", "Min"])
    out["minutes"] = (
        pd.to_numeric(minutes.reset_index(drop=True), errors="coerce").fillna(0)
        if minutes is not None else 0
    )
    position = resolve_column(lineup_df, ["position", "pos", "Pos"])
    out["position"] = position.reset_index(drop=True) if position is not None else ""
    season = resolve_column(lineup_df, ["season", "Season"])
    out["season"] = (
        season.reset_index(drop=True).map(fbref_season_to_display) if season is not None else ""
    )
    date = resolve_column(lineup_df, ["date", "Date"])
    if date is not None:
        out["date"] = pd.to_datetime(date.reset_index(drop=True), errors="coerce")
    else:
        out["date"] = pd.to_datetime(out["match_id"].str[:10], errors="coerce")
    return out


def build_squad_health(lineup_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Settled-XI per match + per-player availability from raw lineups.

    Returns ``(matches_df, players_df)`` with a ``club`` column. ``matches_df``
    has ``date, club, settled_xi_index, settled_xi_index_roll5``; ``players_df``
    has ``club, player, minutes, available_pct``.
    """
    long = build_lineup_long(lineup_df)
    if long.empty:
        return pd.DataFrame(), pd.DataFrame()

    matches = compute_squad_health(long)
    matches = matches.rename(columns={"team": "club"})

    avail = compute_player_availability(long)
    actual_minutes = long.groupby(["team", "player"])["minutes"].sum().reset_index()
    players = avail.merge(actual_minutes, on=["team", "player"], how="left")
    players = players.rename(columns={"team": "club"})
    return matches, players


# --------------------------------------------------------------------------- #
# Player positions (modal, from lineups) + prepared player-stat frame
# --------------------------------------------------------------------------- #
def player_positions(lineup_long: pd.DataFrame) -> pd.DataFrame:
    """Modal *starting* detailed position per (player, team, season)."""
    if lineup_long is None or lineup_long.empty:
        return pd.DataFrame(columns=["player", "team", "season", "position"])
    started = lineup_long[lineup_long["started"]] if "started" in lineup_long else lineup_long
    if started.empty:
        started = lineup_long

    def _mode(s: pd.Series) -> str:
        s = s[s.astype(str).str.len() > 0]
        return s.mode().iloc[0] if not s.mode().empty else ""

    return (
        started.groupby(["player", "team", "season"])["position"]
        .apply(_mode).reset_index()
    )


def _prepare_player_std(
    player_std_df: pd.DataFrame,
    lineup_df: pd.DataFrame | None,
) -> pd.DataFrame:
    """Merge player-season standard stats with lineup-derived detailed positions.

    Produces ``player, team(display), season(display), position, Min, Prog,
    PrgC, Gls, Ast, xG, xAG``. Falls back to the coarse season ``pos`` column
    where no lineup position is available.
    """
    if player_std_df is None or player_std_df.empty:
        return pd.DataFrame()
    stats = rename_by_aliases(player_std_df, PLAYER_STD_ALIASES)
    player = resolve_column(player_std_df, ["player", "Player"])
    team = resolve_column(player_std_df, ["team", "squad", "Squad"])
    season = resolve_column(player_std_df, ["season", "Season"])
    if any(c is None for c in (player, team, season)):
        logger.warning("_prepare_player_std: missing player/team/season columns; skipping.")
        return pd.DataFrame()
    stats = stats.reset_index(drop=True)
    stats["player"] = player.reset_index(drop=True)
    stats["team"] = team.reset_index(drop=True).map(normalise_team)
    stats["season"] = season.reset_index(drop=True).map(fbref_season_to_display)

    coarse = resolve_column(player_std_df, ["pos", "position", "Pos"])
    stats["position"] = coarse.reset_index(drop=True) if coarse is not None else ""

    if lineup_df is not None and not lineup_df.empty:
        positions = player_positions(build_lineup_long(lineup_df))
        if not positions.empty:
            stats = stats.merge(
                positions.rename(columns={"position": "position_lineup"}),
                on=["player", "team", "season"], how="left",
            )
            # Prefer the detailed lineup position; fall back to coarse.
            stats["position"] = stats["position_lineup"].where(
                stats["position_lineup"].astype(str).str.len() > 0, stats["position"]
            )
            stats = stats.drop(columns=["position_lineup"])
    return stats


# --------------------------------------------------------------------------- #
# Wing-backs + Alonso DNA from prepared player stats
# --------------------------------------------------------------------------- #
def build_wing_backs(
    player_std_df: pd.DataFrame,
    lineup_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-season wing-back team aggregates + per-player frame.

    Returns ``(team_df, players_df)``. ``team_df`` carries the dashboard columns
    plus a representative ``date`` for the asymmetry time-series; ``players_df``
    carries ``player, club, season, prog_passes_p90, xag_p90, side``.
    """
    prepared = _prepare_player_std(player_std_df, lineup_df)
    if prepared.empty or "position" not in prepared.columns:
        return pd.DataFrame(), pd.DataFrame()

    team_df = compute_wing_back_metrics(pd.DataFrame(), pd.DataFrame(), prepared)
    if not team_df.empty:
        team_df = team_df.rename(columns={"team": "club"})
        team_df["date"] = team_df["season"].map(_season_mid_date)

    wb = prepared[prepared["position"].apply(classify_position) == "WB"].copy()
    if wb.empty:
        return team_df, pd.DataFrame()
    mins = pd.to_numeric(wb.get("Min"), errors="coerce").replace(0, np.nan)
    wb["prog_passes_p90"] = pd.to_numeric(wb.get("Prog"), errors="coerce") / (mins / 90)
    wb["xag_p90"] = pd.to_numeric(wb.get("xAG"), errors="coerce") / (mins / 90)
    wb["side"] = wb["position"].apply(_wb_side)
    players_df = wb.rename(columns={"team": "club"})[
        ["player", "club", "season", "prog_passes_p90", "xag_p90", "side"]
    ].reset_index(drop=True)
    return team_df, players_df


def build_alonso_dna_table(
    player_std_df: pd.DataFrame,
    lineup_df: pd.DataFrame | None = None,
    squad_health_matches_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Per-season Alonso DNA fingerprint from prepared player stats.

    ``striker_mid_touch_pct`` requires possession touch data that this
    soccerdata version does not expose at player-season level, so it is emitted
    as ``NaN``; the remaining components are real.
    """
    prepared = _prepare_player_std(player_std_df, lineup_df)
    if prepared.empty or "position" not in prepared.columns:
        return pd.DataFrame()
    sh = None
    if squad_health_matches_df is not None and not squad_health_matches_df.empty:
        sh = squad_health_matches_df.rename(columns={"club": "team"})
    dna = compute_alonso_dna(pd.DataFrame(), pd.DataFrame(), prepared, sh)
    if not dna.empty:
        dna = dna.rename(columns={"team": "club"})
    return dna
