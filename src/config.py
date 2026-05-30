"""Central configuration: clubs, seasons, leagues, benchmarks and paths.

All magic numbers and project-wide constants live here so the rest of the
codebase stays free of hardcoded values (see CODING STANDARDS in the spec).
"""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
# Project root is the parent of the ``src`` package directory.
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"

# --------------------------------------------------------------------------- #
# Clubs and seasons to track
# --------------------------------------------------------------------------- #
LEVERKUSEN_SEASONS = ["2020-2021", "2021-2022", "2022-2023", "2023-2024", "2024-2025"]
MADRID_SEASONS = ["2025-2026"]  # partial — 7 months, flag as small sample
CHELSEA_SEASONS = ["2022-2023", "2023-2024", "2024-2025", "2025-2026", "2026-2027"]

LEAGUES: dict[str, list[str]] = {
    "GER-Bundesliga": LEVERKUSEN_SEASONS,
    "ESP-La Liga": MADRID_SEASONS,
    "ENG-Premier League": CHELSEA_SEASONS,
}

TEAM_SLUGS: dict[str, str] = {
    "GER-Bundesliga": "Bayer Leverkusen",
    "ESP-La Liga": "Real Madrid",
    "ENG-Premier League": "Chelsea",
}

# FBref's own short team names (what appears in the read_*_stats index). These
# differ from the display slugs above — notably "Leverkusen" vs "Bayer
# Leverkusen". Used for filtering raw scrapes to the target team.
FBREF_TEAM_NAMES: dict[str, str] = {
    "GER-Bundesliga": "Leverkusen",
    "ESP-La Liga": "Real Madrid",
    "ENG-Premier League": "Chelsea",
}

# Map an FBref short name back to the canonical display name used everywhere
# else (dashboard, processed tables).
FBREF_TO_DISPLAY: dict[str, str] = {
    "Leverkusen": "Bayer Leverkusen",
    "Bayer Leverkusen": "Bayer Leverkusen",
    "Chelsea": "Chelsea",
    "Real Madrid": "Real Madrid",
}

# Convenience reverse-ish lookups used by the dashboard.
CLUB_COLORS: dict[str, str] = {
    "Bayer Leverkusen": "#e8614a",  # Leverkusen red
    "Chelsea": "#5d9fe8",           # Chelsea blue
    "Real Madrid": "#c9a84c",       # Real Madrid gold
}

# --------------------------------------------------------------------------- #
# Manager change annotations for time-series charts
# --------------------------------------------------------------------------- #
MANAGER_EVENTS = [
    {"date": "2022-10-05", "label": "Alonso joins Lev", "color": "#4ade80"},
    {"date": "2025-05-01", "label": "Alonso joins RM", "color": "#c9a84c"},
    {"date": "2026-01-15", "label": "Alonso sacked RM", "color": "#f87171"},
    {"date": "2026-05-17", "label": "Alonso joins CFC", "color": "#5d9fe8"},
]

# --------------------------------------------------------------------------- #
# Alonso's Leverkusen 2023-24 benchmark values (unbeaten season targets)
# --------------------------------------------------------------------------- #
LEV_2324_BENCHMARKS: dict[str, float] = {
    "ppda": 7.5,
    "press_success_pct": 31.0,
    "long_ball_pct": 18.0,
    "prog_passes_p90": 52.0,
    "possession_pct": 57.0,
    "set_piece_goal_pct": 28.0,
    "wb_combined_ga": 39,  # Frimpong + Grimaldo G+A combined that season
    "settled_xi_index": 0.78,
}

ROLLING_WINDOW = 5  # matches


def league_slug(league: str) -> str:
    """Return a filesystem-safe slug for a league name.

    Example: ``"GER-Bundesliga"`` -> ``"GER-Bundesliga"`` (spaces -> underscore).
    """
    return league.replace(" ", "_").replace("/", "-")
