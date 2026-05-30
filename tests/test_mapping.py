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
