"""Unit tests for src.collect using mocked soccerdata."""
from __future__ import annotations

from unittest import mock

import pandas as pd

from src import collect


def _multi_team_df() -> pd.DataFrame:
    return pd.DataFrame({
        "team": ["Bayer Leverkusen", "Bayern Munich", "Real Madrid",
                 "Barcelona", "Chelsea", "Arsenal"],
        "Gls": [80, 90, 85, 70, 60, 65],
    })


def test_team_season_stats_saves_parquet(tmp_path):
    fake_fbref = mock.MagicMock()
    fake_fbref.read_team_season_stats.return_value = _multi_team_df()
    with mock.patch.object(collect, "sd") as fake_sd:
        fake_sd.FBref.return_value = fake_fbref
        result = collect.collect_team_season_stats(output_dir=tmp_path)

    expected = tmp_path / "team_season_GER-Bundesliga_standard.parquet"
    assert expected.exists()
    assert result["succeeded"]
    assert not result["failed"]


def test_collect_handles_scrape_failure(tmp_path):
    def _side_effect(stat_type=None, **kwargs):
        if stat_type == "standard":
            raise RuntimeError("boom")
        return _multi_team_df()

    fake_fbref = mock.MagicMock()
    fake_fbref.read_team_season_stats.side_effect = _side_effect
    with mock.patch.object(collect, "sd") as fake_sd:
        fake_sd.FBref.return_value = fake_fbref
        result = collect.collect_team_season_stats(output_dir=tmp_path)

    # The 'standard' stat type failed for each league...
    assert any("standard" in tag for tag in result["failed"])
    # ...but other stat types still completed.
    assert result["succeeded"]


def test_collect_filters_to_target_team(tmp_path):
    fake_fbref = mock.MagicMock()
    fake_fbref.read_team_season_stats.return_value = _multi_team_df()
    with mock.patch.object(collect, "sd") as fake_sd:
        fake_sd.FBref.return_value = fake_fbref
        collect.collect_team_season_stats(output_dir=tmp_path)

    saved = pd.read_parquet(tmp_path / "team_season_GER-Bundesliga_standard.parquet")
    assert set(saved["team"]) == {"Bayer Leverkusen"}

    saved_cfc = pd.read_parquet(tmp_path / "team_season_ENG-Premier_League_standard.parquet")
    assert set(saved_cfc["team"]) == {"Chelsea"}
