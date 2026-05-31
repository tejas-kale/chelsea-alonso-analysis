"""Tests for the custom FBref advanced-table scraper.

These exercise the HTML parsing in isolation (no network): FBref serves most
secondary tables inside HTML comments, and the scraper must find them there as
well as in the live document.
"""
from __future__ import annotations

import pandas as pd
import pytest

from src import fbref_scraper as fs

_TABLE = """<table id="stats_squads_possession_for">
<thead><tr><th>Rk</th><th>Squad</th><th>Touches</th><th>Mid 3rd</th></tr></thead>
<tbody>
<tr><td>1</td><td>Leverkusen</td><td>600</td><td>250</td></tr>
<tr><td>2</td><td>Bayern</td><td>650</td><td>270</td></tr>
</tbody></table>"""


def test_read_table_inside_comment():
    page = f"<html><body><div>x</div><!-- wrap {_TABLE} end --></body></html>"
    df = fs._read_table_by_id(page, "stats_squads_possession_for")
    assert df is not None
    assert len(df) == 2
    assert {"Squad", "Touches", "Mid 3rd"} <= set(df.columns)


def test_read_table_live():
    page = f"<html><body>{_TABLE}</body></html>"
    assert fs._read_table_by_id(page, "stats_squads_possession_for") is not None


def test_read_table_missing_returns_none():
    assert fs._read_table_by_id("<html></html>", "stats_squads_possession_for") is None


def test_flatten_multiindex():
    df = pd.DataFrame(
        [[1, 2]],
        columns=pd.MultiIndex.from_tuples([("Unnamed: 0", "Rk"), ("Total", "Att")]),
    )
    out = fs._flatten(df)
    assert list(out.columns) == ["Rk", "Total_Att"]


def test_advanced_pages_cover_required_types():
    # The scraper must cover exactly the tables soccerdata 1.9.0 cannot reach.
    assert set(fs.ADVANCED_PAGES) == {
        "passing", "possession", "defense", "goal_shot_creation", "passing_types",
    }


def test_read_team_season_advanced_rejects_unknown(monkeypatch):
    # Build an instance without running soccerdata's network __init__.
    scraper = fs.FBrefAdvanced.__new__(fs.FBrefAdvanced)
    with pytest.raises(ValueError):
        scraper.read_team_season_advanced("not_a_real_type")
