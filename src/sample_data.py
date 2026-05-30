"""Generate synthetic-but-plausible processed data for the dashboard.

This lets the Streamlit app render fully-populated charts without a live scrape
(useful in CI / offline demos). Real data produced by ``src.collect`` +
``src.process`` writes to the same processed-file schema and would simply
replace these files. Run with::

    python -m src.sample_data
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.metrics import add_rolling
from src.config import PROCESSED_DIR
from src.player import (
    CANDIDATE_PLAYERS,
    ROLE_REQUIREMENTS,
    compute_all_fits,
)

logger = logging.getLogger(__name__)
RNG = np.random.default_rng(17)

# (club, season, start_year, n_matches)
CLUB_SEASONS = [
    ("Bayer Leverkusen", "2020-2021", 2020, 24),
    ("Bayer Leverkusen", "2021-2022", 2021, 24),
    ("Bayer Leverkusen", "2022-2023", 2022, 24),
    ("Bayer Leverkusen", "2023-2024", 2023, 24),
    ("Bayer Leverkusen", "2024-2025", 2024, 24),
    ("Chelsea", "2022-2023", 2022, 26),
    ("Chelsea", "2023-2024", 2023, 26),
    ("Chelsea", "2024-2025", 2024, 26),
    ("Chelsea", "2025-2026", 2025, 26),
    ("Chelsea", "2026-2027", 2026, 20),
    ("Real Madrid", "2025-2026", 2025, 18),
]

# Headline metric targets per club-season (mean values around which we sample).
# Lower PPDA / long-ball = more Alonso-like; higher possession / prog passes = more Alonso-like.
TARGETS = {
    # club, season: (ppda, press_success, long_ball, prog_p90, poss, settled_xi)
    ("Bayer Leverkusen", "2020-2021"): (10.8, 26, 24, 42, 52, 0.55),
    ("Bayer Leverkusen", "2021-2022"): (10.2, 27, 23, 44, 53, 0.58),
    ("Bayer Leverkusen", "2022-2023"): (8.8, 29, 20, 48, 55, 0.66),
    ("Bayer Leverkusen", "2023-2024"): (7.5, 31, 18, 52, 57, 0.78),
    ("Bayer Leverkusen", "2024-2025"): (8.0, 30, 19, 50, 56, 0.74),
    ("Chelsea", "2022-2023"): (10.4, 25, 23, 41, 53, 0.52),
    ("Chelsea", "2023-2024"): (10.1, 26, 22, 43, 54, 0.55),
    ("Chelsea", "2024-2025"): (9.7, 27, 21, 45, 55, 0.60),
    ("Chelsea", "2025-2026"): (9.4, 27, 21, 46, 55, 0.62),
    ("Chelsea", "2026-2027"): (8.1, 30, 18.5, 51, 57, 0.73),
    ("Real Madrid", "2025-2026"): (8.3, 29, 19, 49, 56, 0.70),
}


def _noise(scale: float, n: int) -> np.ndarray:
    return RNG.normal(0, scale, n)


def _season_dates(start_year: int, n: int) -> pd.DatetimeIndex:
    return pd.date_range(f"{start_year}-08-15", periods=n, freq="7D")


# --------------------------------------------------------------------------- #
# Match-level: pressing, buildup, squad health
# --------------------------------------------------------------------------- #
def _match_level() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    press_rows, build_rows, health_rows = [], [], []
    for club, season, start_year, n in CLUB_SEASONS:
        ppda, press_succ, long_ball, prog, poss, settled = TARGETS[(club, season)]
        dates = _season_dates(start_year, n)
        common = {"date": dates, "club": [club] * n, "season": [season] * n}

        att_share = 30 + (33 - ppda)  # more aggressive press when ppda is low
        press_rows.append(pd.DataFrame({
            **common,
            "ppda": np.clip(ppda + _noise(1.0, n), 4, 16),
            "press_success_pct": np.clip(press_succ + _noise(2.0, n), 15, 45),
            "att3rd_press_share": np.clip(att_share + _noise(2, n), 20, 55),
            "mid3rd_press_share": np.clip(40 + _noise(2, n), 25, 55),
            "def3rd_press_share": np.clip(25 + _noise(2, n), 10, 45),
            "counter_press_proxy": np.clip(0.6 + (10 - ppda) * 0.03 + _noise(0.05, n), 0.2, 1.2),
        }))
        build_rows.append(pd.DataFrame({
            **common,
            "long_ball_pct": np.clip(long_ball + _noise(1.5, n), 10, 35),
            "prog_passes_p90": np.clip(prog + _noise(3, n), 25, 70),
            "passes_final_third_p90": np.clip(prog * 0.6 + _noise(3, n), 15, 55),
            "short_med_pass_pct": np.clip(82 + (poss - 53) + _noise(2, n), 60, 95),
            "prog_carry_dist_p90": np.clip(220 + (prog - 45) * 4 + _noise(20, n), 100, 450),
            "ball_retention": np.clip(0.85 + (poss - 53) * 0.005 + _noise(0.02, n), 0.6, 0.98),
            "possession_pct": np.clip(poss + _noise(3, n), 40, 70),
            "xg_p90": np.clip(1.4 + (prog - 45) * 0.03 + _noise(0.3, n), 0.4, 3.2),
        }))
        health_rows.append(pd.DataFrame({
            **common,
            "settled_xi_index": np.clip(settled + _noise(0.06, n), 0.2, 1.0),
        }))

    press = add_rolling(pd.concat(press_rows, ignore_index=True),
                        ["ppda", "press_success_pct", "att3rd_press_share",
                         "mid3rd_press_share", "def3rd_press_share", "counter_press_proxy"],
                        group_col="club")
    build = add_rolling(pd.concat(build_rows, ignore_index=True),
                        ["long_ball_pct", "prog_passes_p90", "passes_final_third_p90",
                         "short_med_pass_pct", "prog_carry_dist_p90", "ball_retention",
                         "possession_pct", "xg_p90"], group_col="club")
    health = add_rolling(pd.concat(health_rows, ignore_index=True),
                         ["settled_xi_index"], group_col="club")
    # PPDA keeps a friendlier legacy rolling name too.
    press["rolling_ppda_5"] = press["ppda_roll5"]
    health["settled_xi_index_roll5"] = health["settled_xi_index_roll5"]
    return press, build, health


# --------------------------------------------------------------------------- #
# Season-level: set pieces, wing-backs, DNA
# --------------------------------------------------------------------------- #
def _set_pieces() -> pd.DataFrame:
    rows = []
    for club, season, *_ in CLUB_SEASONS:
        ppda, *_rest = TARGETS[(club, season)]
        quality = (11 - ppda) / 4  # better teams -> more set-piece threat
        rows.append({
            "club": club, "season": season,
            "set_piece_sca_pct": np.clip(18 + quality * 6 + RNG.normal(0, 1), 8, 35),
            "set_piece_gca_pct": np.clip(20 + quality * 7 + RNG.normal(0, 1.5), 8, 38),
            "corners_per_match": np.clip(5 + quality + RNG.normal(0, 0.5), 3, 9),
            "set_piece_xg": np.clip(0.25 + quality * 0.08 + RNG.normal(0, 0.03), 0.1, 0.6),
        })
    return pd.DataFrame(rows)


def _wing_backs() -> tuple[pd.DataFrame, pd.DataFrame]:
    team_rows, player_rows = [], []
    for club, season, start_year, _ in CLUB_SEASONS:
        ppda, _ps, _lb, prog, _poss, _sx = TARGETS[(club, season)]
        attack = (11 - ppda) / 4
        lwb_prog = np.clip(prog * 0.18 + 2 + RNG.normal(0, 0.4), 3, 14)
        rwb_ga = np.clip(0.15 + attack * 0.12 + RNG.normal(0, 0.03), 0.02, 0.7)
        combined_ga = np.clip(18 + attack * 18 + RNG.normal(0, 3), 8, 45)
        team_rows.append({
            "club": club, "season": season,
            "date": pd.Timestamp(f"{start_year}-12-15"),
            "lwb_prog_passes_p90": lwb_prog,
            "rwb_ga_p90": rwb_ga,
            "wb_combined_ga": combined_ga,
            "asymmetry_index": lwb_prog / (rwb_ga + 0.001),
        })
        for side, base_prog, base_xag in [("L", lwb_prog, 0.18), ("R", lwb_prog * 0.7, 0.30)]:
            player_rows.append({
                "club": club, "season": season, "side": side,
                "player": f"{club[:3]}-{side}WB {season[:4]}",
                "prog_passes_p90": base_prog + RNG.normal(0, 0.3),
                "xag_p90": np.clip(base_xag + attack * 0.05 + RNG.normal(0, 0.03), 0.02, 0.6),
            })
    return pd.DataFrame(team_rows), pd.DataFrame(player_rows)


def _alonso_dna() -> pd.DataFrame:
    rows = []
    for club, season, *_ in CLUB_SEASONS:
        ppda, _ps, _lb, prog, _poss, settled = TARGETS[(club, season)]
        attack = (11 - ppda) / 4
        rows.append({
            "club": club, "season": season,
            "dm_prog_passes": np.clip(prog * 0.2 + 1 + RNG.normal(0, 0.3), 4, 16),
            "no10_prog_carries": np.clip(2 + attack * 1.5 + RNG.normal(0, 0.2), 1, 7),
            "striker_mid_touch_pct": np.clip(28 + attack * 4 + RNG.normal(0, 1.5), 18, 45),
            "asymmetry_index": np.clip(8 + attack * 6 + RNG.normal(0, 1), 3, 30),
            "settled_xi_index": settled,
        })
    df = pd.DataFrame(rows)
    comp = ["dm_prog_passes", "no10_prog_carries", "striker_mid_touch_pct",
            "asymmetry_index", "settled_xi_index"]
    z = (df[comp] - df[comp].mean()) / df[comp].std(ddof=0)
    df["dna_score"] = z.mean(axis=1)
    return df


def _player_fits() -> pd.DataFrame:
    """Generate FIFA-style attribute rows for candidate players, then score fits."""
    all_attrs = sorted({a for req in ROLE_REQUIREMENTS.values() for a in req})
    rows = []
    for club, names in CANDIDATE_PLAYERS.items():
        for name in names:
            # Randomised but high-ish attributes; star names get a boost.
            base = RNG.integers(68, 88, len(all_attrs))
            attrs = {a: int(v) for a, v in zip(all_attrs, base)}
            attrs["player"] = name
            attrs["club"] = {"Lev": "Bayer Leverkusen", "Chelsea": "Chelsea",
                             "RM": "Real Madrid"}[club]
            # A plausible FBref performance metric for scatter plots.
            attrs["prog_passes_p90"] = float(np.clip(RNG.normal(45, 8), 25, 70))
            rows.append(attrs)
    df = pd.DataFrame(rows)
    return compute_all_fits(df)


def build_sample_data(processed_dir=PROCESSED_DIR) -> None:
    out = Path(processed_dir)
    out.mkdir(parents=True, exist_ok=True)

    press, build, health = _match_level()
    sp = _set_pieces()
    wb_team, wb_players = _wing_backs()
    dna = _alonso_dna()
    fits = _player_fits()

    files = {
        "pressing": press,
        "buildup": build,
        "squad_health_matches": health,
        "set_pieces": sp,
        "wing_backs_team": wb_team,
        "wing_backs_players": wb_players,
        "alonso_dna": dna,
        "player_fits": fits,
        "squad_health_players": _squad_health_players(),
    }
    for name, df in files.items():
        df.to_parquet(out / f"{name}.parquet", index=False)
        logger.info("Wrote %s (%d rows)", name, len(df))
    print(f"Sample data written to {out} ({len(files)} files).")


def _squad_health_players() -> pd.DataFrame:
    players = ["Reece James", "Cole Palmer", "Levi Colwill", "Romeo Lavia",
               "Moises Caicedo", "Enzo Fernandez", "Marc Cucurella", "Malo Gusto",
               "Nicolas Jackson", "Joao Pedro", "Robert Sanchez", "Wesley Fofana",
               "Noni Madueke", "Christopher Nkunku", "Benoit Badiashile"]
    rows = []
    for p in players:
        avail = float(np.clip(RNG.normal(78, 18), 20, 100))
        rows.append({
            "club": "Chelsea", "player": p,
            "minutes": int(avail / 100 * 26 * 90),
            "available_pct": avail,
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    build_sample_data()
