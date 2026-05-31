"""Tests for the live FBref->processed mapping (src.mapping).

Synthetic frames here use the *real* flattened FBref column names observed in
pressing-data.ipynb (e.g. ``Performance_Int``, ``Total_Att``), so these tests
pin the mapping to ground truth.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import mapping


# --------------------------------------------------------------------------- #
# Normalisation
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("code,expected", [
    ("2324", "2023-2024"),
    ("2021", "2020-2021"),
    ("2526", "2025-2026"),
    ("2627", "2026-2027"),
    ("2023-2024", "2023-2024"),  # already display form
])
def test_fbref_season_to_display(code, expected):
    assert mapping.fbref_season_to_display(code) == expected


@pytest.mark.parametrize("raw,expected", [
    ("Leverkusen", "Bayer Leverkusen"),
    ("Bayer Leverkusen", "Bayer Leverkusen"),
    ("vs Chelsea", "Chelsea"),
    ("Chelsea", "Chelsea"),
    ("Real Madrid", "Real Madrid"),
])
def test_normalise_team(raw, expected):
    assert mapping.normalise_team(raw) == expected


# --------------------------------------------------------------------------- #
# Column resolution
# --------------------------------------------------------------------------- #
def test_resolve_column_suffix_match():
    df = pd.DataFrame({"Performance_Int": [10], "Total_Att": [100]})
    assert mapping.resolve_column(df, ["Int"]).iloc[0] == 10
    assert mapping.resolve_column(df, ["Att"]).iloc[0] == 100
    assert mapping.resolve_column(df, ["Nonexistent"]) is None


def test_rename_by_aliases_drops_unresolved():
    df = pd.DataFrame({"Performance_Int": [10]})
    out = mapping.rename_by_aliases(df, {"Int": ["Int"], "Recov": ["Recov"]})
    assert "Int" in out.columns and "Recov" not in out.columns


# --------------------------------------------------------------------------- #
# Builders
# --------------------------------------------------------------------------- #
def test_build_pressing_def_actions():
    df = pd.DataFrame({
        "date": ["2023-08-15", "2023-08-22"],
        "season": ["2324", "2324"],
        "team": ["Leverkusen", "Leverkusen"],
        "Performance_Fls": [9, 11],
        "Performance_Int": [10, 8],
        "Performance_TklW": [11, 9],
        "Performance_Recov": [45, 54],
    })
    out = mapping.build_pressing(df)
    assert out["def_actions_p90"].iloc[0] == pytest.approx(30)  # 9+10+11
    assert out["counter_press_proxy"].iloc[0] == pytest.approx(0.5)  # 45/90
    assert out["club"].iloc[0] == "Bayer Leverkusen"
    assert out["season"].iloc[0] == "2023-2024"
    # PPDA genuinely unavailable from modern FBref -> NaN.
    assert out["ppda"].isna().all()


def test_build_buildup_real_columns():
    keys = {"date": ["2023-08-15"], "season": ["2324"], "team": ["Chelsea"]}
    passing = pd.DataFrame({**keys, "Total_Att": [100], "Total_Cmp": [550],
                            "Long_Att": [20], "Short_Cmp": [300], "Medium_Cmp": [200],
                            "PrgP": [52], "1/3": [30]})
    possession = pd.DataFrame({**keys, "Carries_PrgDist": [400],
                               "Touches_Touches": [600], "Carries_Mis": [10], "Carries_Dis": [5]})
    standard = pd.DataFrame({**keys, "Poss": [57.0], "Expected_xG": [2.1]})
    out = mapping.build_buildup(passing, possession, standard)
    assert out["long_ball_pct"].iloc[0] == pytest.approx(20.0)
    assert out["possession_pct"].iloc[0] == pytest.approx(57.0)
    assert out["short_med_pass_pct"].iloc[0] == pytest.approx(500 / 550 * 100)
    assert out["prog_passes_p90"].iloc[0] == pytest.approx(52.0)  # Min defaults to 90
    assert "Bayer Leverkusen" not in set(out["club"])  # Chelsea normalises to itself


def test_build_player_fits_pace_alias():
    # SoFIFA exposes sprint_speed, not 'pace' — the builder should alias it.
    df = pd.DataFrame({
        "short_name": ["A. Grimaldo", "Test Player"],
        "vision": [85, 60], "short_passing": [86, 60], "long_passing": [82, 60],
        "composure": [84, 60], "dribbling": [83, 60], "stamina": [88, 60],
        "sprint_speed": [84, 60],
    })
    out = mapping.build_player_fits(df)
    assert "fit_LWB" in out.columns
    assert "pace" in out.columns
    assert out["fit_LWB"].iloc[0] > out["fit_LWB"].iloc[1]
    assert "player" in out.columns


def test_build_pressing_empty():
    assert mapping.build_pressing(pd.DataFrame()).empty


# --------------------------------------------------------------------------- #
# Lineup-dependent builders
# --------------------------------------------------------------------------- #
# 11-man XI with detailed positions, mirroring real read_lineup output.
_XI = [
    ("Hradecky", "GK"), ("Tah", "CB"), ("Hincapie", "CB"), ("Kossounou", "CB"),
    ("Grimaldo", "LB"), ("Frimpong", "RB"), ("Xhaka", "CM"), ("Andrich", "DM"),
    ("Wirtz", "AM"), ("Hofmann", "RW"), ("Boniface", "FW"),
]


def _lineup(n_games: int = 6) -> pd.DataFrame:
    rows = []
    for g in range(1, n_games + 1):
        date = pd.Timestamp("2023-08-15") + pd.Timedelta(weeks=g)
        game = f"{date.date()} Bayer Leverkusen-Opp{g}"
        for name, pos in _XI:
            rows.append(dict(league="GER-Bundesliga", season="2324", game=game,
                             team="Bayer Leverkusen", player=name, jersey_number=1,
                             is_starter=True, position=pos, minutes_played=90))
    return pd.DataFrame(rows)


def _player_std() -> pd.DataFrame:
    return pd.DataFrame({
        "league": ["GER-Bundesliga"] * 7, "season": ["2324"] * 7, "team": ["Leverkusen"] * 7,
        "player": ["Grimaldo", "Frimpong", "Xhaka", "Andrich", "Wirtz", "Boniface", "Tah"],
        "pos": ["DF", "DF", "MF", "MF", "MF", "FW", "DF"],
        "Playing Time_Min": [2800, 2700, 2600, 2400, 2500, 2300, 2900],
        "Progression_PrgP": [210, 150, 250, 180, 160, 40, 90],
        "Progression_PrgC": [90, 140, 40, 30, 160, 70, 20],
        "Performance_Gls": [3, 12, 2, 1, 11, 18, 2],
        "Performance_Ast": [12, 9, 8, 3, 11, 5, 1],
        "Expected_xG": [3.1, 9.5, 1.8, 1.2, 9.0, 15.5, 2.2],
        "Expected_xAG": [10.2, 7.1, 6.5, 2.1, 9.8, 4.0, 0.8],
    })


def test_build_lineup_long():
    out = mapping.build_lineup_long(_lineup(2))
    assert {"date", "match_id", "team", "player", "started", "minutes", "position"} <= set(out.columns)
    assert out["team"].iloc[0] == "Bayer Leverkusen"
    assert out["date"].iloc[0] == pd.Timestamp("2023-08-22")
    assert out["started"].all()


def test_player_positions_modal():
    long = mapping.build_lineup_long(_lineup(3))
    pos = mapping.player_positions(long)
    grimaldo = pos[pos["player"] == "Grimaldo"]["position"].iloc[0]
    assert grimaldo == "LB"


def test_build_squad_health():
    matches, players = mapping.build_squad_health(_lineup(6))
    assert {"date", "club", "settled_xi_index", "settled_xi_index_roll5"} <= set(matches.columns)
    assert matches["settled_xi_index"].iloc[-1] == pytest.approx(1.0)  # unchanged XI
    assert matches["club"].iloc[0] == "Bayer Leverkusen"
    tah = players[players["player"] == "Tah"]
    assert tah["available_pct"].iloc[0] == pytest.approx(100.0)
    assert tah["minutes"].iloc[0] == pytest.approx(6 * 90)


def test_build_wing_backs_sides_and_values():
    team_df, players_df = mapping.build_wing_backs(_player_std(), _lineup())
    row = team_df.iloc[0]
    # Grimaldo PrgP 210 over 2800 min -> 6.75 p90 (only left WB).
    assert row["lwb_prog_passes_p90"] == pytest.approx(210 / (2800 / 90), abs=0.05)
    # Frimpong G+A 21 over 2700 min -> 0.70 p90 (only right WB).
    assert row["rwb_ga_p90"] == pytest.approx(21 / (2700 / 90), abs=0.02)
    assert np.isfinite(row["asymmetry_index"])
    assert row["club"] == "Bayer Leverkusen"

    sides = dict(zip(players_df["player"], players_df["side"]))
    assert sides["Grimaldo"] == "L" and sides["Frimpong"] == "R"
    grimaldo = players_df[players_df["player"] == "Grimaldo"].iloc[0]
    assert grimaldo["prog_passes_p90"] == pytest.approx(210 / (2800 / 90), abs=0.05)


def test_build_alonso_dna():
    dna = mapping.build_alonso_dna_table(_player_std(), _lineup())
    row = dna.iloc[0]
    # DM = Xhaka(CM) + Andrich(DM): mean of PrgP p90.
    expected_dm = np.mean([250 / (2600 / 90), 180 / (2400 / 90)])
    assert row["dm_prog_passes"] == pytest.approx(expected_dm, abs=0.1)
    # No.10 = Wirtz(AM) progressive carries p90.
    assert row["no10_prog_carries"] == pytest.approx(160 / (2500 / 90), abs=0.1)
    # Striker mid-third touch% needs possession data we don't have -> NaN.
    assert pd.isna(row["striker_mid_touch_pct"])
    assert row["club"] == "Bayer Leverkusen"


# --------------------------------------------------------------------------- #
# Understat PPDA builders
# --------------------------------------------------------------------------- #
def _understat() -> pd.DataFrame:
    # One row per match, mirroring soccerdata.Understat.read_team_match_stats.
    return pd.DataFrame({
        "league": ["GER-Bundesliga"] * 3,
        "season": ["2324"] * 3,
        "game": ["g1", "g2", "g3"],
        "date": pd.to_datetime(["2023-08-19", "2023-08-26", "2023-09-02"]),
        "home_team": ["Bayer Leverkusen", "RB Leipzig", "Bayer Leverkusen"],
        "away_team": ["RB Leipzig", "Bayer Leverkusen", "Bayern Munich"],
        "home_ppda": [8.0, 12.0, 7.0],
        "away_ppda": [11.0, 9.0, 13.0],
        "home_xg": [2.1, 1.0, 2.5],
        "away_xg": [0.8, 1.4, 1.1],
    })


def test_build_ppda_understat_reshape():
    out = mapping.build_ppda_understat(_understat())
    # Two rows per match -> 6 rows; clubs normalised.
    assert len(out) == 6
    lev = out[out["club"] == "Bayer Leverkusen"].sort_values("date")
    # Leverkusen PPDA: home g1 = 8.0, away g2 = 9.0, home g3 = 7.0.
    assert list(lev["ppda"]) == pytest.approx([8.0, 9.0, 7.0])
    assert "rolling_ppda_5" in out.columns
    assert set(lev["opponent"]) == {"RB Leipzig", "Bayern Munich"}


def test_build_ppda_understat_empty():
    assert mapping.build_ppda_understat(pd.DataFrame()).empty


def test_merge_pressing_fills_ppda():
    proxy = pd.DataFrame({
        "club": ["Bayer Leverkusen", "Bayer Leverkusen"],
        "date": pd.to_datetime(["2023-08-19", "2023-09-02"]),
        "def_actions_p90": [30.0, 28.0],
        "ppda": [float("nan"), float("nan")],  # placeholder from proxy builder
    })
    ppda = pd.DataFrame({
        "club": ["Bayer Leverkusen", "Bayer Leverkusen"],
        "date": pd.to_datetime(["2023-08-19", "2023-09-02"]),
        "ppda": [8.0, 7.0],
        "rolling_ppda_5": [float("nan"), float("nan")],
    })
    merged = mapping.merge_pressing(proxy, ppda)
    assert list(merged["ppda"]) == pytest.approx([8.0, 7.0])  # real PPDA, not NaN
    assert "def_actions_p90" in merged.columns


def test_merge_pressing_handles_empty_sides():
    proxy = pd.DataFrame({"club": ["Chelsea"], "date": pd.to_datetime(["2026-08-15"]),
                          "def_actions_p90": [25.0]})
    assert mapping.merge_pressing(proxy, pd.DataFrame()).equals(proxy)
    assert mapping.merge_pressing(pd.DataFrame(), proxy).equals(proxy)
