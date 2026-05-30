"""Smoke tests: every Streamlit page must run without raising.

Uses Streamlit's AppTest harness. Sample data is generated first so charts
actually populate; pages must also survive missing data (they call st.stop()),
so these tests double as a no-crash guarantee for the Definition of Done.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from src.sample_data import build_sample_data

ROOT = Path(__file__).resolve().parent.parent
PAGES = [
    ROOT / "app.py",
    ROOT / "pages" / "1_Pressing.py",
    ROOT / "pages" / "2_Buildup.py",
    ROOT / "pages" / "3_Set_Pieces.py",
    ROOT / "pages" / "4_Wing_Backs.py",
    ROOT / "pages" / "5_Alonso_DNA.py",
    ROOT / "pages" / "6_Squad_Health.py",
    ROOT / "pages" / "7_Player_Roles.py",
]


@pytest.fixture(scope="module", autouse=True)
def _ensure_sample_data():
    build_sample_data()


AppTest = pytest.importorskip("streamlit.testing.v1").AppTest


@pytest.mark.parametrize("page", PAGES, ids=[p.name for p in PAGES])
def test_page_runs_without_exception(page):
    at = AppTest.from_file(str(page), default_timeout=30)
    at.run()
    assert not at.exception, f"{page.name} raised: {at.exception}"
