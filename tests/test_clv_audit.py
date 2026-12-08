"""Unit tests for v1.1 Opening-to-Closing CLV Audit & Quarter-Line Asian Handicap settlement."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from beidan.features.clv_audit import (
    StatSummary,
    audit_upstream_glitches,
    eval_ah_rule,
    settle_asian_handicap,
)


def test_settle_asian_handicap_integer_and_half_lines() -> None:
    # Half line -0.5: win by >=1 -> +(odds-1), draw/loss -> -1
    assert settle_asian_handicap(1, -0.5, 1.95) == pytest.approx(0.95)
    assert settle_asian_handicap(0, -0.5, 1.95) == pytest.approx(-1.0)
    # Integer line +1.0: lose by 1 -> push (0.0), draw -> full win, lose by 2 -> full loss
    assert settle_asian_handicap(-1, 1.0, 1.90) == pytest.approx(0.0)
    assert settle_asian_handicap(0, 1.0, 1.90) == pytest.approx(0.90)
    assert settle_asian_handicap(-2, 1.0, 1.90) == pytest.approx(-1.0)


def test_settle_asian_handicap_quarter_lines() -> None:
    # +0.75 splits into +0.5 and +1.0:
    # draw -> full win; lose by 1 -> half loss (-0.5); lose by 2 -> full loss (-1.0)
    assert settle_asian_handicap(0, 0.75, 2.00) == pytest.approx(1.0)
    assert settle_asian_handicap(-1, 0.75, 2.00) == pytest.approx(-0.5)
    assert settle_asian_handicap(-2, 0.75, 2.00) == pytest.approx(-1.0)

    # -0.75 splits into -0.5 and -1.0:
    # win by 1 -> half win (+0.5*(odds-1)); win by 2 -> full win; draw -> full loss
    assert settle_asian_handicap(1, -0.75, 2.00) == pytest.approx(0.5)
    assert settle_asian_handicap(2, -0.75, 2.00) == pytest.approx(1.0)
    assert settle_asian_handicap(0, -0.75, 2.00) == pytest.approx(-1.0)

    # +0.25 splits into 0.0 and +0.5: draw -> half win
    assert settle_asian_handicap(0, 0.25, 1.96) == pytest.approx(0.48)
    # -0.25 splits into 0.0 and -0.5: draw -> half loss
    assert settle_asian_handicap(0, -0.25, 1.96) == pytest.approx(-0.5)


def test_stat_summary_exact_math_and_edge_cases() -> None:
    empty = StatSummary.from_array([])
    assert empty.n == 0 and empty.p_value == 1.0

    one = StatSummary.from_array([0.05])
    assert one.n == 1 and one.mean == pytest.approx(0.05) and one.se == 0.0

    vals = [1.0, 1.0, 1.0, -1.0]
    s = StatSummary.from_array(vals)
    assert s.n == 4
    assert s.mean == pytest.approx(0.5)
    expected_sd = math.sqrt(((0.5**2) * 3 + (-1.5) ** 2) / 3.0)
    expected_se = expected_sd / 2.0
    assert s.se == pytest.approx(expected_se)
    assert s.t_stat == pytest.approx(0.5 / expected_se)
    assert 0.0 < s.p_value < 1.0


def test_ah_sanity_guard_purges_upstream_scraper_glitches() -> None:
    df = pd.DataFrame(
        [
            {
                "hg": 1,
                "ag": 2,
                "AHh": -0.5,
                "AHCh": -0.5,
                "PAHH": 1.90,
                "PAHA": 2.00,
                "po_ahh": 0.513,
                "po_aha": 0.487,
                "pc_ahh": 0.510,
                "pc_aha": 0.490,
                "MaxAHH": 1.92,
                "MaxAHA": 22.00,  # Known Football-Data.co.uk 25/26 scraper glitch
                "fav_is_h": 1,
            },
            {
                "hg": 0,
                "ag": 1,
                "AHh": -0.5,
                "AHCh": -0.5,
                "PAHH": 1.95,
                "PAHA": 1.95,
                "po_ahh": 0.500,
                "po_aha": 0.500,
                "pc_ahh": 0.490,
                "pc_aha": 0.510,
                "MaxAHH": 1.98,
                "MaxAHA": 2.06,  # Valid +3% EV soft-book price
                "fav_is_h": 1,
            },
        ]
    )
    glitches = audit_upstream_glitches(df)
    assert glitches["MaxAHA_purged"] == 1
    assert glitches["MaxAHH_purged"] == 0

    clean = eval_ah_rule(df, ("MaxAHH", "MaxAHA"), ev_threshold=1.02, underdog_only=True, apply_sanity_guard=True)
    assert clean["purged_glitches"] == 1
    assert clean["n"] == 1
    assert clean["avg_odds"] == pytest.approx(2.06)
    assert clean["roi"]["mean"] == pytest.approx(1.06)
