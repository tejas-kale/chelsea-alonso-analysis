"""FIFA / SoFIFA attribute role-fit scoring.

Each Alonso-system role is described by a vector of minimum desirable attribute
values. A player's fit for a role is the mean of per-attribute attainment ratios
(capped at 1.0), giving a 0.0–1.0 score.
"""
from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Role requirement vectors (SoFIFA attribute names)
# --------------------------------------------------------------------------- #
ROLE_REQUIREMENTS: dict[str, dict[str, int]] = {
    "LWB_playmaker": {
        "vision": 80, "short_passing": 84, "long_passing": 78,
        "composure": 80, "dribbling": 78, "stamina": 80, "pace": 78,
    },
    "RWB_attacker": {
        "pace": 83, "crossing": 80, "finishing": 72,
        "stamina": 82, "dribbling": 76, "acceleration": 82,
    },
    "DM_pass_conductor": {
        "short_passing": 82, "vision": 78, "long_passing": 84,
        "composure": 82, "positioning": 76, "stamina": 78,
    },
    "DM_press_anchor": {
        "defensive_awareness": 80, "interceptions": 78, "standing_tackle": 78,
        "aggression": 76, "stamina": 83, "strength": 76,
    },
    "AM_no10": {
        "dribbling": 82, "vision": 83, "short_passing": 83,
        "reactions": 82, "ball_control": 83, "agility": 80,
    },
    "ST_drops_deep": {
        "short_passing": 70, "dribbling": 76, "off_the_ball": 78,
        "composure": 76, "positioning": 80, "sprint_speed": 78,
    },
    "CB_ball_playing": {
        "short_passing": 75, "long_passing": 78, "composure": 78,
        "heading_accuracy": 82, "standing_tackle": 82, "marking": 80,
    },
}

# Mapping from requirement key -> output column name produced by compute_all_fits.
ROLE_TO_COLUMN: dict[str, str] = {
    "LWB_playmaker": "fit_LWB",
    "RWB_attacker": "fit_RWB",
    "DM_pass_conductor": "fit_DM_pass",
    "DM_press_anchor": "fit_DM_press",
    "AM_no10": "fit_AM_no10",
    "ST_drops_deep": "fit_ST",
    "CB_ball_playing": "fit_CB",
}
COLUMN_TO_ROLE: dict[str, str] = {v: k for k, v in ROLE_TO_COLUMN.items()}

# --------------------------------------------------------------------------- #
# Candidate players for the Lev -> Chelsea comparison
# --------------------------------------------------------------------------- #
CANDIDATE_PLAYERS: dict[str, list[str]] = {
    "Lev": [
        "Alejandro Grimaldo", "Jeremie Frimpong", "Granit Xhaka", "Robert Andrich",
        "Florian Wirtz", "Jonas Hofmann", "Victor Boniface", "Jonathan Tah",
        "Piero Hincapie",
    ],
    "Chelsea": [
        "Marc Cucurella", "Reece James", "Malo Gusto", "Moises Caicedo",
        "Romeo Lavia", "Cole Palmer", "Enzo Fernandez", "Nicolas Jackson",
        "Levi Colwill", "Joao Pedro", "Kiernan Dewsbury-Hall",
    ],
    "RM": [
        "Kylian Mbappe", "Vinicius Junior", "Jude Bellingham", "Aurélien Tchouaméni",
    ],
}

# Lev -> Chelsea positional mapping shown on the Player Roles page.
LEV_TO_CHELSEA_MAP: list[dict[str, str]] = [
    {"role": "LWB", "lev": "Alejandro Grimaldo", "chelsea": "Marc Cucurella", "rating": "amber"},
    {"role": "RWB", "lev": "Jeremie Frimpong", "chelsea": "Malo Gusto", "rating": "amber"},
    {"role": "DM (pass)", "lev": "Granit Xhaka", "chelsea": "Enzo Fernandez", "rating": "amber"},
    {"role": "DM (press)", "lev": "Robert Andrich", "chelsea": "Moises Caicedo", "rating": "green"},
    {"role": "AM no10", "lev": "Florian Wirtz", "chelsea": "Cole Palmer", "rating": "green"},
    {"role": "ST drops", "lev": "Victor Boniface", "chelsea": "Joao Pedro", "rating": "amber"},
    {"role": "CB", "lev": "Jonathan Tah", "chelsea": "Levi Colwill", "rating": "green"},
]

_NAME_COLUMN_CANDIDATES = ["player", "name", "short_name", "long_name", "player_name"]


def compute_role_fit_score(player_attrs: dict, role: str) -> float:
    """Return a 0.0–1.0 fit score for ``player_attrs`` against ``role``.

    score = mean over the role's attributes of ``min(player[attr], req) / req``.
    Missing attributes contribute 0. Unknown roles raise ``KeyError``.
    """
    requirements = ROLE_REQUIREMENTS[role]
    if not requirements:
        return 0.0
    total = 0.0
    for attr, req in requirements.items():
        try:
            value = float(player_attrs[attr])
        except (KeyError, TypeError, ValueError):
            value = 0.0
        if value < 0:
            value = 0.0
        total += min(value, req) / req
    return total / len(requirements)


def compute_all_fits(sofifa_df: pd.DataFrame) -> pd.DataFrame:
    """Compute fit scores for all 7 roles for every player in ``sofifa_df``.

    Adds the seven ``fit_*`` columns and a ``best_role`` column (the requirement
    key with the highest fit). The input frame is returned unmodified plus the
    new columns; an empty input yields an empty frame with the expected columns.
    """
    fit_cols = list(ROLE_TO_COLUMN.values())
    if sofifa_df is None or sofifa_df.empty:
        return pd.DataFrame(columns=list(getattr(sofifa_df, "columns", [])) + fit_cols + ["best_role"])

    df = sofifa_df.copy()
    attr_records = df.to_dict(orient="records")
    for role, col in ROLE_TO_COLUMN.items():
        df[col] = [compute_role_fit_score(rec, role) for rec in attr_records]

    df["best_role"] = df[fit_cols].idxmax(axis=1).map(COLUMN_TO_ROLE)
    return df


def get_name_column(df: pd.DataFrame) -> str | None:
    """Best-effort detection of the player-name column in a SoFIFA frame."""
    for cand in _NAME_COLUMN_CANDIDATES:
        if cand in df.columns:
            return cand
    return None


def all_candidate_names() -> list[str]:
    """Flat list of every tagged candidate player across all clubs."""
    return [name for names in CANDIDATE_PLAYERS.values() for name in names]
