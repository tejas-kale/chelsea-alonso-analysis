"""Build processed dashboard tables from raw FBref/SoFIFA parquet files.

Strategy: generate the synthetic demo dataset first as a guaranteed baseline,
then overwrite individual tables with *live* builds wherever the required raw
files are present and yield data. This keeps ``python -m src.process`` crash-free
and the dashboard always populated, while using real data when it exists.

Tables wired to live data: ``buildup``, ``set_pieces``, ``player_fits`` and a
``pressing`` proxy (defensive actions; see :mod:`src.mapping` for why PPDA is not
available from current FBref). Player-lineup–dependent tables (``wing_backs``,
``alonso_dna``, ``squad_health``) remain on demo data pending a reliable
per-match lineup source.

Run with::

    python -m src.process
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from src.config import LEAGUES, PROCESSED_DIR, RAW_DIR, league_slug
from src.mapping import (
    build_alonso_dna_table,
    build_buildup,
    build_player_fits,
    build_ppda_understat,
    build_pressing,
    build_set_pieces,
    build_squad_health,
    build_wing_backs,
    merge_pressing,
)
from src.sample_data import build_sample_data

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _load_raw(raw_dir: Path, kind: str, stat: str, slug: str) -> pd.DataFrame:
    """Load one raw parquet file (``{kind}_{slug}_{stat}.parquet``) or empty."""
    path = raw_dir / f"{kind}_{slug}_{stat}.parquet"
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_parquet(path)
    except Exception as exc:  # noqa: BLE001
        logger.error("Could not read %s: %s", path, exc)
        return pd.DataFrame()


def _load_understat(raw_dir: Path, slug: str) -> pd.DataFrame:
    """Load the Understat team-match parquet for a league slug, or empty."""
    path = raw_dir / f"understat_{slug}.parquet"
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_parquet(path)
    except Exception as exc:  # noqa: BLE001
        logger.error("Could not read %s: %s", path, exc)
        return pd.DataFrame()


def _has_raw_data(raw_dir: Path) -> bool:
    return raw_dir.exists() and any(raw_dir.glob("*.parquet"))


def _write(df: pd.DataFrame, out: Path, name: str) -> bool:
    """Write a processed table if non-empty. Returns True on success."""
    if df is None or df.empty:
        return False
    df.to_parquet(out / f"{name}.parquet", index=False)
    logger.info("LIVE  %s.parquet (%d rows)", name, len(df))
    return True


def build_live_tables(raw_dir: Path, out: Path) -> list[str]:
    """Build every live-wired table across all leagues. Returns table names written."""
    pressing, buildup, set_pieces, ppda = [], [], [], []
    for league in LEAGUES:
        slug = league_slug(league)
        pressing.append(build_pressing(_load_raw(raw_dir, "team_match", "misc", slug)))
        ppda.append(build_ppda_understat(_load_understat(raw_dir, slug)))
        buildup.append(build_buildup(
            _load_raw(raw_dir, "team_match", "passing", slug),
            _load_raw(raw_dir, "team_match", "possession", slug),
            _load_raw(raw_dir, "team_match", "standard", slug),
        ))
        set_pieces.append(build_set_pieces(
            _load_raw(raw_dir, "team_season", "goal_shot_creation", slug),
            _load_raw(raw_dir, "team_season", "passing_types", slug),
        ))

    def _concat(frames):
        frames = [f for f in frames if f is not None and not f.empty]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    written = []
    # Pressing = FBref def-actions proxy enriched with real Understat PPDA.
    pressing_df = merge_pressing(_concat(pressing), _concat(ppda))
    if _write(pressing_df, out, "pressing"):
        written.append("pressing")
    if _write(_concat(buildup), out, "buildup"):
        written.append("buildup")
    if _write(_concat(set_pieces), out, "set_pieces"):
        written.append("set_pieces")

    sofifa = pd.DataFrame()
    sofifa_path = raw_dir / "sofifa_players.parquet"
    if sofifa_path.exists():
        try:
            sofifa = pd.read_parquet(sofifa_path)
        except Exception as exc:  # noqa: BLE001
            logger.error("Could not read sofifa_players.parquet: %s", exc)
    if _write(build_player_fits(sofifa), out, "player_fits"):
        written.append("player_fits")

    # --- Player-lineup-dependent tables (squad health, wing-backs, DNA) --- #
    def _concat(frames):
        frames = [f for f in frames if f is not None and not f.empty]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def _read_per_league(filename_fmt: str) -> pd.DataFrame:
        frames = []
        for lg in LEAGUES:
            path = raw_dir / filename_fmt.format(slug=league_slug(lg))
            if path.exists():
                try:
                    frames.append(pd.read_parquet(path))
                except Exception as exc:  # noqa: BLE001
                    logger.error("Could not read %s: %s", path, exc)
        return _concat(frames)

    lineups = _read_per_league("lineup_{slug}.parquet")
    player_std = _read_per_league("player_season_{slug}_standard.parquet")

    sh_matches, sh_players = build_squad_health(lineups)
    if _write(sh_matches, out, "squad_health_matches"):
        written.append("squad_health_matches")
    if _write(sh_players, out, "squad_health_players"):
        written.append("squad_health_players")

    wb_team, wb_players = build_wing_backs(player_std, lineups)
    if _write(wb_team, out, "wing_backs_team"):
        written.append("wing_backs_team")
    if _write(wb_players, out, "wing_backs_players"):
        written.append("wing_backs_players")

    if _write(build_alonso_dna_table(player_std, lineups, sh_matches), out, "alonso_dna"):
        written.append("alonso_dna")
    return written


def main(raw_dir: str | Path = RAW_DIR, processed_dir: str | Path = PROCESSED_DIR) -> None:
    raw_dir = Path(raw_dir)
    out = Path(processed_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Baseline: synthetic demo so the dashboard always has every table.
    build_sample_data(out)

    if not _has_raw_data(raw_dir):
        logger.warning(
            "No raw data in %s — using synthetic demo dataset only. "
            "Run `python -m src.collect` first to enable live tables.", raw_dir,
        )
        return

    written = build_live_tables(raw_dir, out)
    if written:
        logger.info("Overwrote with LIVE data: %s", ", ".join(written))
    else:
        logger.warning("Raw data present but no live tables could be built; kept demo data.")


if __name__ == "__main__":
    main()
