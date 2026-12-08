"""Unit tests for v1.3 15-League Efficiency Frontier & AH Steam-Move Decomposition."""

from __future__ import annotations

import pandas as pd
import pytest

from beidan.features.efficiency_frontier import decompose_ah_steam_moves
from beidan.features.loader import ALL_15_LEAGUES, TIER2_LEAGUES, league_tier


def test_league_tier_classification_and_counts() -> None:
    assert len(ALL_15_LEAGUES) == 15
    assert len(TIER2_LEAGUES) == 10
    assert league_tier("E0") == "Tier1_Top5"
    assert league_tier("sp1") == "Tier1_Top5"
    assert league_tier("N1") == "Tier2_TopDiv"
    assert league_tier("T1") == "Tier2_TopDiv"
    assert league_tier("E1") == "Tier2_Div2"
    assert league_tier("SP2") == "Tier2_Div2"
    assert league_tier("MLS") == "Other"


def test_decompose_ah_steam_moves_classifies_same_favorable_and_adverse() -> None:
    df = pd.DataFrame(
        [
            # Row 1: Home bet (-0.5) wins 2-0; closing line moved favorably to -0.75 (steam!)
            {
                "hg": 2, "ag": 0, "AHh": -0.5, "AHCh": -0.75,
                "PAHH": 1.90, "PAHA": 2.00, "po_ahh": 0.513, "po_aha": 0.487,
                "pc_ahh": 0.520, "pc_aha": 0.480, "MaxAHH": 2.04, "MaxAHA": 1.98,
            },
            # Row 2: Away bet (+0.5) loses 2-0; closing line moved favorably for away (+0.5 -> +0.25, i.e. AHCh=-0.25)
            {
                "hg": 2, "ag": 0, "AHh": -0.5, "AHCh": -0.25,
                "PAHH": 2.00, "PAHA": 1.90, "po_ahh": 0.487, "po_aha": 0.513,
                "pc_ahh": 0.490, "pc_aha": 0.510, "MaxAHH": 1.98, "MaxAHA": 2.04,
            },
            # Row 3: Home bet (-0.5) wins 1-0; closing line stayed identical (-0.5)
            {
                "hg": 1, "ag": 0, "AHh": -0.5, "AHCh": -0.5,
                "PAHH": 1.90, "PAHA": 2.00, "po_ahh": 0.513, "po_aha": 0.487,
                "pc_ahh": 0.530, "pc_aha": 0.470, "MaxAHH": 2.02, "MaxAHA": 1.96,
            },
            # Row 4: Home bet (-0.5) loses 0-1; closing line moved against home (-0.5 -> -0.25)
            {
                "hg": 0, "ag": 1, "AHh": -0.5, "AHCh": -0.25,
                "PAHH": 1.90, "PAHA": 2.00, "po_ahh": 0.513, "po_aha": 0.487,
                "pc_ahh": 0.480, "pc_aha": 0.520, "MaxAHH": 2.04, "MaxAHA": 1.96,
            },
            # Row 5: Corrupted scraper quote (MaxAHA=22.00) must be purged by sanity guard
            {
                "hg": 0, "ag": 2, "AHh": -0.5, "AHCh": -0.5,
                "PAHH": 1.90, "PAHA": 2.00, "po_ahh": 0.513, "po_aha": 0.487,
                "pc_ahh": 0.513, "pc_aha": 0.487, "MaxAHH": 1.92, "MaxAHA": 22.00,
            },
        ]
    )
    res = decompose_ah_steam_moves(df, ev_threshold=1.02)
    assert res["same_line"]["n"] == 1
    assert res["same_line"]["mean"] == pytest.approx(1.02)
    assert res["favorable_steam_move"]["n"] == 2
    assert res["adverse_line_move"]["n"] == 1
    assert res["favorable_move_share"] == pytest.approx(2.0 / 3.0, abs=1e-4)
