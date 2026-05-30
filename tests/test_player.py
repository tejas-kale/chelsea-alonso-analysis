"""Unit tests for src.player role-fit scoring."""
from __future__ import annotations

import pandas as pd
import pytest
from unidecode import unidecode

from src import player
from src.player import ROLE_REQUIREMENTS, compute_all_fits, compute_role_fit_score


def test_role_fit_perfect_match():
    attrs = dict(ROLE_REQUIREMENTS["LWB_playmaker"])
    assert compute_role_fit_score(attrs, "LWB_playmaker") == pytest.approx(1.0)


def test_role_fit_zero():
    attrs = {attr: 0 for attr in ROLE_REQUIREMENTS["LWB_playmaker"]}
    assert compute_role_fit_score(attrs, "LWB_playmaker") == pytest.approx(0.0)


def test_role_fit_partial():
    attrs = {attr: req * 0.5 for attr, req in ROLE_REQUIREMENTS["LWB_playmaker"].items()}
    assert compute_role_fit_score(attrs, "LWB_playmaker") == pytest.approx(0.5, abs=1e-6)


def test_missing_attribute_graceful():
    # Perfect on every attribute except 'vision', which is absent entirely.
    attrs = {attr: req for attr, req in ROLE_REQUIREMENTS["LWB_playmaker"].items()
             if attr != "vision"}
    n = len(ROLE_REQUIREMENTS["LWB_playmaker"])
    score = compute_role_fit_score(attrs, "LWB_playmaker")
    assert score == pytest.approx((n - 1) / n, abs=1e-6)


def test_best_role_assigned():
    # All LWB attributes maxed, everything else absent -> LWB is the best fit.
    attrs = {attr: 99 for attr in ROLE_REQUIREMENTS["LWB_playmaker"]}
    attrs["player"] = "Test Playmaker"
    df = compute_all_fits(pd.DataFrame([attrs]))
    assert df["best_role"].iloc[0] == "LWB_playmaker"
    assert df["fit_LWB"].iloc[0] == pytest.approx(1.0)


def test_all_candidates_present():
    names = player.all_candidate_names()
    # Build a SoFIFA-like frame with a couple of attribute columns.
    df = pd.DataFrame({
        "player": names,
        "vision": [80] * len(names),
        "short_passing": [80] * len(names),
        "pace": [80] * len(names),
    })
    out = compute_all_fits(df)
    out_norm = {unidecode(n).lower() for n in out["player"]}
    for name in names:
        assert unidecode(name).lower() in out_norm


def test_compute_all_fits_adds_all_columns():
    df = pd.DataFrame({"player": ["X"], "vision": [70]})
    out = compute_all_fits(df)
    for col in ["fit_LWB", "fit_RWB", "fit_DM_pass", "fit_DM_press",
                "fit_AM_no10", "fit_ST", "fit_CB", "best_role"]:
        assert col in out.columns
