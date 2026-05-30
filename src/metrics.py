"""Derived metric computation for the Alonso analytics dashboard.

All functions are pure: they take ``pd.DataFrame`` inputs and return a
``pd.DataFrame``. They never read from disk or the network, which keeps them
trivially unit-testable with synthetic data. The expected input columns are
flat (single-level) names — the collection layer is responsible for flattening
FBref's multi-index columns before handing data to these functions.

Conventions
-----------
* Per-match frames carry the key columns ``date``, ``match_id``, ``team`` and
  (where relevant) ``opponent``.
* "p90" metrics divide by ``Min / 90`` using the per-match ``Min`` column.
* Rolling metrics use :data:`src.config.ROLLING_WINDOW` and require a full
  window (partial windows are ``NaN``).
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.config import ROLLING_WINDOW

logger = logging.getLogger(__name__)

KEY_COLS = ["date", "match_id", "team"]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _safe_div(num: pd.Series, den: pd.Series, fill: float = np.nan) -> pd.Series:
    """Element-wise division that returns ``fill`` where the denominator is 0."""
    num = pd.to_numeric(num, errors="coerce")
    den = pd.to_numeric(den, errors="coerce")
    out = num / den.replace({0: np.nan})
    return out.fillna(fill) if not np.isnan(fill) else out


def _series(df: pd.DataFrame, col: str, default: float = np.nan) -> pd.Series:
    """Return ``df[col]`` as a numeric Series, or a default-filled Series if absent."""
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce")
    return pd.Series(default, index=df.index, dtype="float64")


def _per90(value: pd.Series, minutes: pd.Series) -> pd.Series:
    """Convert a raw count to a per-90 rate using a minutes column."""
    return _safe_div(value, pd.to_numeric(minutes, errors="coerce") / 90.0)


def add_rolling(
    df: pd.DataFrame,
    columns: list[str],
    window: int = ROLLING_WINDOW,
    group_col: str = "team",
    sort_col: str = "date",
    suffix: str | None = None,
) -> pd.DataFrame:
    """Append a trailing rolling mean for each column in ``columns``.

    Partial windows yield ``NaN`` (``min_periods == window``). When ``group_col``
    is present the rolling mean is computed independently per group.
    """
    df = df.copy()
    if sort_col in df.columns:
        df = df.sort_values(sort_col).reset_index(drop=True)
    suffix = suffix if suffix is not None else f"_roll{window}"
    for col in columns:
        roll_name = f"rolling_{col}_{window}" if suffix == "_legacy" else f"{col}{suffix}"
        if col not in df.columns:
            df[roll_name] = np.nan
            continue
        if group_col in df.columns:
            df[roll_name] = (
                df.groupby(group_col)[col]
                .transform(lambda s: s.rolling(window, min_periods=window).mean())
            )
        else:
            df[roll_name] = df[col].rolling(window, min_periods=window).mean()
    return df


def classify_position(position: str) -> str:
    """Map a raw FBref position string to a coarse tactical role bucket.

    Returns one of: ``WB``, ``DM``, ``AM``, ``ST``, ``CB``, ``GK`` or ``OTHER``.
    """
    if not isinstance(position, str) or not position:
        return "OTHER"
    pos = position.upper()
    # Order matters: wing-backs / full-backs first.
    if "WB" in pos or "LB" in pos or "RB" in pos:
        return "WB"
    if "CB" in pos:
        return "CB"
    if "DM" in pos:
        return "DM"
    if "AM" in pos or "SS" in pos or "LW" in pos or "RW" in pos:
        return "AM"
    if "FW" in pos or "ST" in pos or "CF" in pos:
        return "ST"
    if "CM" in pos or "MF" in pos:
        return "DM"
    if "GK" in pos:
        return "GK"
    return "OTHER"


# --------------------------------------------------------------------------- #
# Pressing
# --------------------------------------------------------------------------- #
def compute_ppda(match_df: pd.DataFrame) -> pd.DataFrame:
    """Compute PPDA (passes allowed per defensive action) per match.

    Expected columns
    -----------------
    ``opp_mid_3rd_passes``, ``opp_att_3rd_passes`` — opponent passes attempted in
    the middle and attacking thirds (the numerator), plus the team's defensive
    actions in those zones: ``press_mid_3rd``, ``press_att_3rd``,
    ``tkl_mid_3rd``, ``tkl_att_3rd`` and ``interceptions``.

    Returns
    -------
    DataFrame with ``[date, match_id, team, opponent, ppda, rolling_ppda_5]``.
    """
    if match_df.empty:
        return pd.DataFrame(
            columns=["date", "match_id", "team", "opponent", "ppda", "rolling_ppda_5"]
        )

    df = match_df.copy()
    numerator = (
        pd.to_numeric(df.get("opp_mid_3rd_passes", 0), errors="coerce").fillna(0)
        + pd.to_numeric(df.get("opp_att_3rd_passes", 0), errors="coerce").fillna(0)
    )
    den_cols = ["press_mid_3rd", "press_att_3rd", "tkl_mid_3rd", "tkl_att_3rd", "interceptions"]
    denominator = sum(
        pd.to_numeric(df.get(c, 0), errors="coerce").fillna(0) for c in den_cols
    )
    df["ppda"] = _safe_div(numerator, denominator)

    out_cols = [c for c in ["date", "match_id", "team", "opponent"] if c in df.columns]
    df = df[out_cols + ["ppda"]]
    df = add_rolling(df, ["ppda"], suffix="_legacy")
    df = df.rename(columns={f"rolling_ppda_{ROLLING_WINDOW}": "rolling_ppda_5"})
    return df


def compute_press_metrics(match_df: pd.DataFrame) -> pd.DataFrame:
    """Pressing intensity / zone split per match.

    Expected columns: ``Pressures``, ``Succ``, ``Att_3rd``, ``Mid_3rd``,
    ``Def_3rd`` (defense table) and ``Recov`` (misc table).
    """
    cols = [
        "press_success_pct", "att3rd_press_share", "mid3rd_press_share",
        "def3rd_press_share", "counter_press_proxy",
    ]
    if match_df.empty:
        return pd.DataFrame(columns=KEY_COLS + cols)

    df = match_df.copy()
    pressures = pd.to_numeric(df.get("Pressures", np.nan), errors="coerce")
    df["press_success_pct"] = _safe_div(df.get("Succ"), pressures) * 100
    df["att3rd_press_share"] = _safe_div(df.get("Att_3rd"), pressures) * 100
    df["mid3rd_press_share"] = _safe_div(df.get("Mid_3rd"), pressures) * 100
    df["def3rd_press_share"] = _safe_div(df.get("Def_3rd"), pressures) * 100
    df["counter_press_proxy"] = pd.to_numeric(df.get("Recov", np.nan), errors="coerce") / 90.0

    df = add_rolling(df, cols)
    return df


# --------------------------------------------------------------------------- #
# Build-up
# --------------------------------------------------------------------------- #
def _merge_on_keys(*frames: pd.DataFrame) -> pd.DataFrame:
    """Outer-merge frames on whichever of :data:`KEY_COLS` they share."""
    frames = [f for f in frames if f is not None and not f.empty]
    if not frames:
        return pd.DataFrame()
    merged = frames[0].copy()
    for nxt in frames[1:]:
        keys = [c for c in KEY_COLS if c in merged.columns and c in nxt.columns]
        if keys:
            merged = merged.merge(nxt, on=keys, how="outer", suffixes=("", "_dup"))
        else:
            merged = pd.concat([merged.reset_index(drop=True),
                                nxt.reset_index(drop=True)], axis=1)
        merged = merged.loc[:, ~merged.columns.str.endswith("_dup")]
    return merged


def compute_buildup_metrics(
    pass_df: pd.DataFrame,
    poss_df: pd.DataFrame,
    std_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build-up / progression metrics per match from passing, possession & standard tables."""
    out_cols = [
        "long_ball_pct", "prog_passes_p90", "passes_final_third_p90",
        "short_med_pass_pct", "prog_carry_dist_p90", "ball_retention",
        "possession_pct", "xg_p90",
    ]
    df = _merge_on_keys(pass_df, poss_df, std_df)
    if df.empty:
        return pd.DataFrame(columns=KEY_COLS + out_cols)

    minutes = pd.to_numeric(df.get("Min", 90), errors="coerce").fillna(90)

    # Passing
    df["long_ball_pct"] = _safe_div(df.get("Long_Att"), df.get("Att")) * 100
    df["prog_passes_p90"] = _per90(df.get("Prog"), minutes)
    df["passes_final_third_p90"] = _per90(df.get("1/3"), minutes)
    short_med = (
        pd.to_numeric(df.get("Short_Cmp", 0), errors="coerce").fillna(0)
        + pd.to_numeric(df.get("Med_Cmp", 0), errors="coerce").fillna(0)
    )
    df["short_med_pass_pct"] = _safe_div(short_med, df.get("Cmp")) * 100

    # Possession
    df["prog_carry_dist_p90"] = _per90(df.get("Carries_PrgDist"), minutes)
    mis_dis = (
        pd.to_numeric(df.get("Mis", 0), errors="coerce").fillna(0)
        + pd.to_numeric(df.get("Dis", 0), errors="coerce").fillna(0)
    )
    df["ball_retention"] = 1 - _safe_div(mis_dis, df.get("Touches"))

    # Standard
    poss_source = df["Poss"] if "Poss" in df.columns else df.get("possession_pct")
    df["possession_pct"] = pd.to_numeric(poss_source, errors="coerce")
    df["xg_p90"] = _per90(df.get("xG"), minutes)

    df = add_rolling(df, out_cols)
    return df


# --------------------------------------------------------------------------- #
# Set pieces
# --------------------------------------------------------------------------- #
def compute_set_piece_metrics(
    gsc_df: pd.DataFrame,
    pass_types_df: pd.DataFrame,
) -> pd.DataFrame:
    """Set-piece shot/goal creation share plus corner & free-kick volume per match."""
    out_cols = ["set_piece_sca_pct", "set_piece_gca_pct", "corners_per_match", "fk_per_match"]
    df = _merge_on_keys(gsc_df, pass_types_df)
    if df.empty:
        return pd.DataFrame(columns=KEY_COLS + out_cols)

    df["set_piece_sca_pct"] = _safe_div(df.get("PassDead_SCA"), df.get("SCA")) * 100
    df["set_piece_gca_pct"] = _safe_div(df.get("PassDead_GCA"), df.get("GCA")) * 100
    df["corners_per_match"] = pd.to_numeric(df.get("CK", np.nan), errors="coerce")
    df["fk_per_match"] = pd.to_numeric(df.get("FK", np.nan), errors="coerce")

    df = add_rolling(df, out_cols)
    return df


# --------------------------------------------------------------------------- #
# Wing-backs
# --------------------------------------------------------------------------- #
def compute_wing_back_metrics(
    player_pass_df: pd.DataFrame,
    player_poss_df: pd.DataFrame,
    player_std_df: pd.DataFrame,
) -> pd.DataFrame:
    """Per-team-per-season wing-back output metrics.

    Player-level inputs must carry ``player``, ``team``, ``season`` and
    ``position`` columns. Players are kept when their position classifies as a
    wing-back / full-back (``WB``).
    """
    agg_cols = [
        "lwb_prog_passes_p90", "rwb_ga_p90", "wb_combined_ga", "asymmetry_index",
    ]
    players = _per_player_wb_frame(player_pass_df, player_poss_df, player_std_df)
    if players.empty:
        return pd.DataFrame(columns=["team", "season"] + agg_cols)

    rows = []
    for (team, season), grp in players.groupby(["team", "season"]):
        left = grp[grp["side"] == "L"]
        right = grp[grp["side"] == "R"]
        lwb_prog = left["prog_passes_p90"].mean() if not left.empty else np.nan
        rwb_ga = right["ga_p90"].mean() if not right.empty else np.nan
        combined_ga = (
            pd.to_numeric(grp.get("goals", 0), errors="coerce").fillna(0).sum()
            + pd.to_numeric(grp.get("assists", 0), errors="coerce").fillna(0).sum()
        )
        rwb_ga_val = 0.0 if pd.isna(rwb_ga) else rwb_ga
        asymmetry = (lwb_prog if not pd.isna(lwb_prog) else 0.0) / (rwb_ga_val + 0.001)
        rows.append({
            "team": team, "season": season,
            "lwb_prog_passes_p90": lwb_prog,
            "rwb_ga_p90": rwb_ga,
            "wb_combined_ga": combined_ga,
            "asymmetry_index": asymmetry,
        })
    return pd.DataFrame(rows)


def _per_player_wb_frame(
    player_pass_df: pd.DataFrame,
    player_poss_df: pd.DataFrame,
    player_std_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build a per-player wing-back frame with p90 metrics and a left/right side tag."""
    keys = ["player", "team", "season"]
    frames = [f for f in (player_pass_df, player_poss_df, player_std_df)
              if f is not None and not f.empty]
    if not frames:
        return pd.DataFrame()
    merged = frames[0].copy()
    for nxt in frames[1:]:
        join = [c for c in keys if c in merged.columns and c in nxt.columns]
        merged = merged.merge(nxt, on=join or None, how="outer", suffixes=("", "_dup"))
        merged = merged.loc[:, ~merged.columns.str.endswith("_dup")]

    if "position" not in merged.columns:
        return pd.DataFrame()
    merged["role"] = merged["position"].apply(classify_position)
    wb = merged[merged["role"] == "WB"].copy()
    if wb.empty:
        return pd.DataFrame()

    minutes = _series(wb, "Min", 90).fillna(90)
    wb["prog_passes_p90"] = _per90(_series(wb, "Prog"), minutes)
    wb["prog_carries_p90"] = _per90(_series(wb, "PrgC"), minutes)
    wb["carries_final_third_p90"] = _per90(_series(wb, "Carries_1/3"), minutes)
    wb["key_passes_p90"] = _per90(_series(wb, "KP"), minutes)
    goals = _series(wb, "Gls", 0).fillna(0)
    assists = _series(wb, "Ast", 0).fillna(0)
    wb["goals"] = goals
    wb["assists"] = assists
    wb["goals_p90"] = _per90(goals, minutes)
    wb["assists_p90"] = _per90(assists, minutes)
    wb["ga_p90"] = _per90(goals + assists, minutes)
    xg_xa = _series(wb, "xG", 0).fillna(0) + _series(wb, "xAG", 0).fillna(0)
    wb["xg_xa_p90"] = _per90(xg_xa, minutes)
    wb["crosses_p90"] = _per90(_series(wb, "Crs"), minutes)

    # Left/right side from raw position string (default left if ambiguous).
    def _side(pos: str) -> str:
        p = pos.upper() if isinstance(pos, str) else ""
        if p.startswith("R") or "RB" in p or "RWB" in p:
            return "R"
        return "L"

    wb["side"] = wb["position"].apply(_side)
    return wb


# --------------------------------------------------------------------------- #
# Squad health
# --------------------------------------------------------------------------- #
def compute_squad_health(
    lineup_df: pd.DataFrame,
    window: int = ROLLING_WINDOW,
    overlap_threshold: int = 7,
) -> pd.DataFrame:
    """Settled-XI index per match.

    ``lineup_df`` is a long frame with one row per (match, player) and a boolean
    ``started`` column, plus ``date``, ``match_id``, ``team`` and ``player``.

    For each match the index is the fraction of the trailing ``window`` *prior*
    matches whose starting XI shares at least ``overlap_threshold`` players with
    the current match's XI. Matches with no prior history yield ``NaN``.
    """
    if lineup_df.empty or "started" not in lineup_df.columns:
        return pd.DataFrame(columns=["date", "match_id", "team", "settled_xi_index"])

    df = lineup_df.copy()
    df = df[df["started"].astype(bool)]
    rows = []
    for team, grp in df.groupby("team"):
        # Ordered list of (match_id, date, set-of-starters) for this team.
        match_order = (
            grp.groupby(["match_id", "date"])["player"].apply(set).reset_index()
        )
        match_order = match_order.sort_values("date").reset_index(drop=True)
        xis = list(match_order["player"])
        for i in range(len(match_order)):
            prior = xis[max(0, i - window):i]
            if not prior:
                idx = np.nan
            else:
                shared = sum(
                    1 for p in prior if len(xis[i] & p) >= overlap_threshold
                )
                idx = shared / len(prior)
            rows.append({
                "date": match_order.loc[i, "date"],
                "match_id": match_order.loc[i, "match_id"],
                "team": team,
                "settled_xi_index": idx,
            })
    out = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    out = add_rolling(out, ["settled_xi_index"], window=window)
    return out


def compute_player_availability(lineup_df: pd.DataFrame) -> pd.DataFrame:
    """Per-player availability / rotation stats for a squad.

    Returns one row per (team, player) with ``available_pct``,
    ``minutes_lost_to_injury`` and a season-level ``rotation_depth``.
    """
    cols = ["team", "player", "available_pct", "minutes_lost_to_injury", "rotation_depth"]
    if lineup_df.empty:
        return pd.DataFrame(columns=cols)

    df = lineup_df.copy()
    rows = []
    for team, grp in df.groupby("team"):
        total_matches = grp["match_id"].nunique()
        started = grp[grp.get("started", False).astype(bool)] if "started" in grp else grp
        rotation_depth = started["player"].nunique()
        for player, pgrp in grp.groupby("player"):
            starts = int(pgrp.get("started", pd.Series(dtype=bool)).astype(bool).sum())
            available_pct = (starts / total_matches * 100) if total_matches else np.nan
            actual_min = pd.to_numeric(pgrp.get("minutes", 0), errors="coerce").fillna(0).sum()
            expected_min = total_matches * 90
            rows.append({
                "team": team,
                "player": player,
                "available_pct": available_pct,
                "minutes_lost_to_injury": max(expected_min - actual_min, 0),
                "rotation_depth": rotation_depth,
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Alonso DNA
# --------------------------------------------------------------------------- #
def _zscore(series: pd.Series) -> pd.Series:
    series = pd.to_numeric(series, errors="coerce")
    std = series.std(ddof=0)
    if not std or np.isnan(std):
        return pd.Series(0.0, index=series.index)
    return (series - series.mean()) / std


def compute_alonso_dna(
    player_pass_df: pd.DataFrame,
    player_poss_df: pd.DataFrame,
    player_std_df: pd.DataFrame,
    squad_health_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """3-box-3 system fingerprint per team-season.

    Produces proxy components (DM progressive passing, No.10 progressive carries,
    striker drop-deep, asymmetry, stability) and a z-scored ``dna_score``.
    """
    out_cols = [
        "dm_prog_passes", "no10_prog_carries", "striker_mid_touch_pct",
        "asymmetry_index", "settled_xi_index", "dna_score",
    ]
    keys = ["player", "team", "season"]
    frames = [f for f in (player_pass_df, player_poss_df, player_std_df)
              if f is not None and not f.empty]
    if not frames:
        return pd.DataFrame(columns=["team", "season"] + out_cols)

    merged = frames[0].copy()
    for nxt in frames[1:]:
        join = [c for c in keys if c in merged.columns and c in nxt.columns]
        merged = merged.merge(nxt, on=join or None, how="outer", suffixes=("", "_dup"))
        merged = merged.loc[:, ~merged.columns.str.endswith("_dup")]
    if "position" not in merged.columns:
        return pd.DataFrame(columns=["team", "season"] + out_cols)

    merged["role"] = merged["position"].apply(classify_position)
    minutes = _series(merged, "Min", 90).fillna(90)
    merged["prog_passes_p90"] = _per90(_series(merged, "Prog"), minutes)
    merged["prog_carries_p90"] = _per90(_series(merged, "PrgC"), minutes)
    touches = _series(merged, "Touches")
    mid_touches = _series(merged, "Touches_Mid3rd")
    merged["mid_touch_pct"] = _safe_div(mid_touches, touches) * 100

    rows = []
    for (team, season), grp in merged.groupby(["team", "season"]):
        dm = grp[grp["role"].isin(["DM"])]
        am = grp[grp["role"].isin(["AM"])]
        st = grp[grp["role"].isin(["ST"])]
        rows.append({
            "team": team, "season": season,
            "dm_prog_passes": dm["prog_passes_p90"].mean() if not dm.empty else np.nan,
            "no10_prog_carries": am["prog_carries_p90"].mean() if not am.empty else np.nan,
            "striker_mid_touch_pct": st["mid_touch_pct"].mean() if not st.empty else np.nan,
        })
    dna = pd.DataFrame(rows)

    # Join wing-back asymmetry and squad stability where available.
    wb = compute_wing_back_metrics(player_pass_df, player_poss_df, player_std_df)
    if not wb.empty:
        dna = dna.merge(wb[["team", "season", "asymmetry_index"]],
                        on=["team", "season"], how="left")
    else:
        dna["asymmetry_index"] = np.nan

    if squad_health_df is not None and not squad_health_df.empty \
            and "settled_xi_index" in squad_health_df.columns:
        stab = (squad_health_df.groupby("team")["settled_xi_index"].mean()
                .reset_index().rename(columns={"settled_xi_index": "settled_xi_index"}))
        dna = dna.merge(stab, on="team", how="left")
    else:
        dna["settled_xi_index"] = np.nan

    component_cols = [
        "dm_prog_passes", "no10_prog_carries", "striker_mid_touch_pct",
        "asymmetry_index", "settled_xi_index",
    ]
    z = pd.DataFrame({c: _zscore(dna[c]) for c in component_cols})
    dna["dna_score"] = z.mean(axis=1)
    for c in out_cols:
        if c not in dna.columns:
            dna[c] = np.nan
    return dna[["team", "season"] + out_cols]
