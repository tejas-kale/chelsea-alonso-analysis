"""Unit tests for src.metrics using synthetic data."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import metrics
from src.config import ROLLING_WINDOW


def _keys(n: int, team: str = "Chelsea") -> dict:
    return {
        "date": pd.date_range("2024-01-01", periods=n, freq="7D"),
        "match_id": list(range(1, n + 1)),
        "team": [team] * n,
    }


def test_ppda_basic():
    df = pd.DataFrame({
        **_keys(1),
        "opponent": ["Arsenal"],
        "opp_mid_3rd_passes": [150],
        "opp_att_3rd_passes": [150],
        "press_mid_3rd": [10],
        "press_att_3rd": [10],
        "tkl_mid_3rd": [8],
        "tkl_att_3rd": [7],
        "interceptions": [5],
    })
    out = metrics.compute_ppda(df)
    # numerator 300 / denominator 40 = 7.5
    assert out["ppda"].iloc[0] == pytest.approx(7.5, abs=0.1)
    assert "rolling_ppda_5" in out.columns


def test_ppda_rolling():
    n = 10
    # Increasing press intensity -> falling PPDA, but exact values don't matter.
    df = pd.DataFrame({
        **_keys(n),
        "opponent": ["X"] * n,
        "opp_mid_3rd_passes": [100] * n,
        "opp_att_3rd_passes": [100] * n,
        "press_mid_3rd": list(range(10, 10 + n)),
        "press_att_3rd": [5] * n,
        "tkl_mid_3rd": [5] * n,
        "tkl_att_3rd": [5] * n,
        "interceptions": [5] * n,
    })
    out = metrics.compute_ppda(df).sort_values("date").reset_index(drop=True)
    # Window of 5: the 4th match (iloc 3) still lacks a full window -> NaN.
    assert np.isnan(out["rolling_ppda_5"].iloc[3])
    # The 5th match (iloc 4) is the first full window -> not NaN.
    assert not np.isnan(out["rolling_ppda_5"].iloc[4])
    # Last match equals the mean of the trailing 5 ppda values (iloc 5..9).
    expected = out["ppda"].iloc[5:10].mean()
    assert out["rolling_ppda_5"].iloc[9] == pytest.approx(expected, abs=1e-9)


def test_press_metrics_zones():
    df = pd.DataFrame({
        **_keys(1),
        "Pressures": [100],
        "Succ": [31],
        "Att_3rd": [40],
        "Mid_3rd": [35],
        "Def_3rd": [25],
        "Recov": [54],
    })
    out = metrics.compute_press_metrics(df)
    assert out["att3rd_press_share"].iloc[0] == pytest.approx(40.0)
    assert out["mid3rd_press_share"].iloc[0] == pytest.approx(35.0)
    assert out["def3rd_press_share"].iloc[0] == pytest.approx(25.0)
    assert out["press_success_pct"].iloc[0] == pytest.approx(31.0)
    assert out["counter_press_proxy"].iloc[0] == pytest.approx(0.6)


def _buildup_frames(n: int = 1):
    keys = _keys(n)
    pass_df = pd.DataFrame({
        **keys, "Long_Att": [20] * n, "Att": [100] * n, "Prog": [52] * n,
        "1/3": [30] * n, "Short_Cmp": [300] * n, "Med_Cmp": [200] * n,
        "Cmp": [550] * n, "Min": [90] * n,
    })
    poss_df = pd.DataFrame({
        **keys, "Carries_PrgDist": [400] * n, "Mis": [10] * n, "Dis": [5] * n,
        "Touches": [600] * n, "Min": [90] * n,
    })
    std_df = pd.DataFrame({
        **keys, "Poss": [57.0] * n, "xG": [2.1] * n, "Min": [90] * n,
    })
    return pass_df, poss_df, std_df


def test_long_ball_pct():
    pass_df, poss_df, std_df = _buildup_frames(1)
    out = metrics.compute_buildup_metrics(pass_df, poss_df, std_df)
    assert out["long_ball_pct"].iloc[0] == pytest.approx(20.0)


def test_buildup_metrics_all_columns():
    pass_df, poss_df, std_df = _buildup_frames(1)
    out = metrics.compute_buildup_metrics(pass_df, poss_df, std_df)
    required = [
        "long_ball_pct", "prog_passes_p90", "passes_final_third_p90",
        "short_med_pass_pct", "prog_carry_dist_p90", "ball_retention",
        "possession_pct", "xg_p90",
    ]
    for col in required:
        assert col in out.columns, f"missing column {col}"
        assert not out[col].isna().any(), f"unexpected NaN in {col}"
    # Spot-check a couple of derived values.
    assert out["possession_pct"].iloc[0] == pytest.approx(57.0)
    assert out["short_med_pass_pct"].iloc[0] == pytest.approx(500 / 550 * 100)
    assert out["ball_retention"].iloc[0] == pytest.approx(1 - 15 / 600)


def test_asymmetry_index_nonzero():
    player_std = pd.DataFrame({
        "player": ["Grimaldo", "Frimpong"],
        "team": ["Leverkusen", "Leverkusen"],
        "season": ["2023-2024", "2023-2024"],
        "position": ["LB", "RB"],
        "Min": [3000, 3000],
        "Prog": [200, 100],
        "Gls": [0, 0],
        "Ast": [10, 0],  # right WB has 0 G+A -> denominator guard kicks in
    })
    empty = pd.DataFrame()
    out = metrics.compute_wing_back_metrics(empty, empty, player_std)
    assert not out.empty
    asym = out["asymmetry_index"].iloc[0]
    assert np.isfinite(asym)
    assert out["rwb_ga_p90"].iloc[0] == pytest.approx(0.0)


def test_settled_xi_basic():
    # 5 matches, identical XI -> index 1.0 at the last match.
    same_players = [f"P{i}" for i in range(1, 12)]
    rows = []
    for m in range(1, 6):
        for p in same_players:
            rows.append({"date": f"2024-0{m}-01", "match_id": m,
                         "team": "Chelsea", "player": p, "started": True})
    same = metrics.compute_squad_health(pd.DataFrame(rows))
    assert same["settled_xi_index"].iloc[-1] == pytest.approx(1.0)

    # 5 matches, completely different XI -> index 0.0 at the last match.
    rows = []
    for m in range(1, 6):
        for j in range(1, 12):
            rows.append({"date": f"2024-0{m}-01", "match_id": m,
                         "team": "Chelsea", "player": f"m{m}_p{j}", "started": True})
    diff = metrics.compute_squad_health(pd.DataFrame(rows))
    assert diff["settled_xi_index"].iloc[-1] == pytest.approx(0.0)


def test_rolling_window_constant():
    # Guard against the window drifting from the configured value.
    assert ROLLING_WINDOW == 5
