"""Data collection via the ``soccerdata`` package (FBref + SoFIFA).

Run as a script to populate ``data/raw`` with parquet files::

    python -m src.collect           # or: python src/collect.py

Every scrape is isolated in its own ``try/except`` so one failing table does not
abort the rest. A summary of successes and failures is logged at the end.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd

try:  # soccerdata is heavy; import lazily-friendly but keep module attr for mocking.
    import soccerdata as sd
except Exception:  # pragma: no cover - exercised only when dependency missing
    sd = None  # type: ignore

from src.config import FBREF_TEAM_NAMES, LEAGUES, RAW_DIR, league_slug

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger(__name__)

TEAM_SEASON_STAT_TYPES = [
    "standard", "keeper", "keeper_adv", "shooting", "passing", "passing_types",
    "goal_shot_creation", "defense", "possession", "playing_time", "misc",
]
TEAM_MATCH_STAT_TYPES = ["schedule", "defense", "passing", "possession", "standard", "misc"]
# read_player_season_stats only supports these stat types in soccerdata. The
# 'standard' table already carries Progression_PrgP / Progression_PrgC plus
# Performance (Gls/Ast) and Expected (xG/xAG), which is all the player-level
# metrics need; detailed positions come from the lineup data instead.
PLAYER_SEASON_STAT_TYPES = ["standard", "shooting", "playing_time", "misc"]

# FC24 / FC25 SoFIFA version ids (approximate; "all" is the safe default).
SOFIFA_VERSIONS = "all"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten a MultiIndex column frame to underscore-joined single-level names."""
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = [
            "_".join(str(level) for level in col if str(level) and "Unnamed" not in str(level))
            for col in df.columns
        ]
    return df


def _filter_to_team(df: pd.DataFrame, team_token: str) -> pd.DataFrame:
    """Return only the rows belonging to the team identified by ``team_token``.

    Matching is a case-insensitive substring test so FBref short names work
    regardless of display variant (``"Leverkusen"`` matches ``"Bayer
    Leverkusen"``). Opponent rows (``"vs <team>"``) are excluded. The team field
    may live in the index (FBref's typical MultiIndex) or as a plain column;
    index levels are reset to columns so the saved parquet keeps full context.
    Frames without a team field are returned unchanged.
    """
    if df is None or df.empty:
        return pd.DataFrame() if df is None else df
    if isinstance(df.index, pd.MultiIndex) or df.index.name is not None:
        df = df.reset_index()
    if "team" in df.columns:
        names = df["team"].astype(str)
        is_opponent = names.str.strip().str.lower().str.startswith("vs ")
        matches = names.str.contains(team_token, case=False, na=False) & ~is_opponent
        return df[matches].reset_index(drop=True)
    return df


def _save_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    logger.info("Saved %d rows -> %s", len(df), path)


def _print_summary(succeeded: list[str], failed: list[str]) -> None:
    logger.info("=" * 60)
    logger.info("COLLECTION SUMMARY")
    logger.info("  succeeded (%d): %s", len(succeeded), ", ".join(succeeded) or "none")
    logger.info("  failed    (%d): %s", len(failed), ", ".join(failed) or "none")
    logger.info("=" * 60)


# --------------------------------------------------------------------------- #
# Team season stats
# --------------------------------------------------------------------------- #
def collect_team_season_stats(output_dir: str | Path = RAW_DIR) -> dict[str, list[str]]:
    """Pull every team-season stat type for each tracked league/season."""
    output_dir = Path(output_dir)
    succeeded: list[str] = []
    failed: list[str] = []
    for league, seasons in LEAGUES.items():
        team = FBREF_TEAM_NAMES[league]
        slug = league_slug(league)
        for stat_type in TEAM_SEASON_STAT_TYPES:
            tag = f"team_season:{slug}:{stat_type}"
            logger.info("Pulling %s for %s %s...", stat_type, league, seasons)
            try:
                fbref = sd.FBref(leagues=league, seasons=seasons)
                df = fbref.read_team_season_stats(stat_type=stat_type)
                df = _flatten_columns(df)
                df = _filter_to_team(df, team)
                _save_parquet(df, output_dir / f"team_season_{slug}_{stat_type}.parquet")
                succeeded.append(tag)
            except Exception as exc:  # noqa: BLE001 - isolate per-table failures
                logger.error("FAILED %s: %s", tag, exc)
                failed.append(tag)
    _print_summary(succeeded, failed)
    return {"succeeded": succeeded, "failed": failed}


# --------------------------------------------------------------------------- #
# Team match stats
# --------------------------------------------------------------------------- #
def collect_team_match_stats(output_dir: str | Path = RAW_DIR) -> dict[str, list[str]]:
    """Pull per-match team stats (for rolling averages)."""
    output_dir = Path(output_dir)
    succeeded: list[str] = []
    failed: list[str] = []
    for league, seasons in LEAGUES.items():
        team = FBREF_TEAM_NAMES[league]
        slug = league_slug(league)
        for stat_type in TEAM_MATCH_STAT_TYPES:
            tag = f"team_match:{slug}:{stat_type}"
            logger.info("Pulling match %s for %s %s...", stat_type, league, seasons)
            try:
                fbref = sd.FBref(leagues=league, seasons=seasons)
                df = fbref.read_team_match_stats(stat_type=stat_type, team=team)
                df = _flatten_columns(df)
                if isinstance(df.index, pd.MultiIndex) or df.index.name is not None:
                    df = df.reset_index()
                _save_parquet(df, output_dir / f"team_match_{slug}_{stat_type}.parquet")
                succeeded.append(tag)
            except Exception as exc:  # noqa: BLE001
                logger.error("FAILED %s: %s", tag, exc)
                failed.append(tag)
    _print_summary(succeeded, failed)
    return {"succeeded": succeeded, "failed": failed}


# --------------------------------------------------------------------------- #
# Player season stats
# --------------------------------------------------------------------------- #
def collect_player_season_stats(output_dir: str | Path = RAW_DIR) -> dict[str, list[str]]:
    """Pull player-level season stats for role/wing-back/DNA analysis."""
    output_dir = Path(output_dir)
    succeeded: list[str] = []
    failed: list[str] = []
    for league, seasons in LEAGUES.items():
        slug = league_slug(league)
        for stat_type in PLAYER_SEASON_STAT_TYPES:
            tag = f"player_season:{slug}:{stat_type}"
            logger.info("Pulling player %s for %s %s...", stat_type, league, seasons)
            try:
                fbref = sd.FBref(leagues=league, seasons=seasons)
                df = fbref.read_player_season_stats(stat_type=stat_type)
                df = _flatten_columns(df)
                if isinstance(df.index, pd.MultiIndex) or df.index.name is not None:
                    df = df.reset_index()
                _save_parquet(df, output_dir / f"player_season_{slug}_{stat_type}.parquet")
                succeeded.append(tag)
            except Exception as exc:  # noqa: BLE001
                logger.error("FAILED %s: %s", tag, exc)
                failed.append(tag)
    _print_summary(succeeded, failed)
    return {"succeeded": succeeded, "failed": failed}


# --------------------------------------------------------------------------- #
# Match lineups (for settled-XI / squad-health + detailed positions)
# --------------------------------------------------------------------------- #
def collect_lineups(output_dir: str | Path = RAW_DIR) -> dict[str, list[str]]:
    """Pull per-match starting lineups for each tracked league/season.

    ``read_lineup`` scrapes one match report per game, so this is the slowest
    collection step. Output carries ``game, team, player, is_starter, position,
    minutes_played`` and is filtered to the target club. Saved to
    ``data/raw/lineup_{league_slug}.parquet``.
    """
    output_dir = Path(output_dir)
    succeeded: list[str] = []
    failed: list[str] = []
    for league, seasons in LEAGUES.items():
        team = FBREF_TEAM_NAMES[league]
        slug = league_slug(league)
        tag = f"lineup:{slug}"
        logger.info("Pulling lineups for %s %s (slow — one report per game)...", league, seasons)
        try:
            fbref = sd.FBref(leagues=league, seasons=seasons)
            df = fbref.read_lineup()
            df = _flatten_columns(df)
            if isinstance(df.index, pd.MultiIndex) or df.index.name is not None:
                df = df.reset_index()
            df = _filter_to_team(df, team)
            _save_parquet(df, output_dir / f"lineup_{slug}.parquet")
            succeeded.append(tag)
        except Exception as exc:  # noqa: BLE001
            logger.error("FAILED %s: %s", tag, exc)
            failed.append(tag)
    _print_summary(succeeded, failed)
    return {"succeeded": succeeded, "failed": failed}


# --------------------------------------------------------------------------- #
# SoFIFA ratings
# --------------------------------------------------------------------------- #
def collect_sofifa_ratings(
    output_dir: str | Path = RAW_DIR,
    kaggle_csv: str | Path | None = None,
) -> pd.DataFrame:
    """Pull SoFIFA player ratings, falling back to a Kaggle CSV on failure.

    Returns the saved DataFrame (empty on total failure). Never raises.
    """
    output_dir = Path(output_dir)
    out_path = output_dir / "sofifa_players.parquet"
    try:
        sofifa = sd.SoFIFA(versions=SOFIFA_VERSIONS)
        df = sofifa.read_ratings()
        df = _flatten_columns(df)
        if isinstance(df.index, pd.MultiIndex) or df.index.name is not None:
            df = df.reset_index()
        _save_parquet(df, out_path)
        return df
    except Exception as exc:  # noqa: BLE001
        logger.error("SoFIFA scrape failed: %s", exc)
        fallback = Path(kaggle_csv) if kaggle_csv else output_dir / "kaggle_players.csv"
        if fallback.exists():
            logger.warning("Falling back to Kaggle CSV at %s", fallback)
            df = pd.read_csv(fallback)
            _save_parquet(df, out_path)
            return df
        logger.error(
            "No SoFIFA data and no Kaggle fallback found. Download the "
            "'stefanoleone992' FIFA dataset CSV and place it at %s, then re-run.",
            fallback,
        )
        return pd.DataFrame()


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main(output_dir: str | Path = RAW_DIR) -> None:
    """Run the full collection pipeline."""
    logger.info("Starting full data collection into %s", output_dir)
    collect_team_season_stats(output_dir)
    collect_team_match_stats(output_dir)
    collect_player_season_stats(output_dir)
    collect_lineups(output_dir)
    collect_sofifa_ratings(output_dir)
    logger.info("Collection pipeline finished.")


if __name__ == "__main__":
    main()
