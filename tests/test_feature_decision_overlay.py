"""Unit tests for the empirically validated Top-5 League Feature Decision Overlay (Module 6, v1.2)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, List

import pytest

from beidan.common.types import (
    ExpectedGoals,
    MatchProbabilityAnalysis,
    ModelParameters,
    SolverDiagnostics,
)
from beidan.features.decision_overlay import (
    MatchFeatureContext,
    evaluate_match_decision,
    format_module6_summary,
    rank_candidates_for_summary,
)


def _make_analysis(
    event_id: str,
    match_name: str,
    p_h: float,
    p_d: float,
    p_a: float,
    p_over25: float,
    p_blowout: float,
    p_one_goal: float,
) -> MatchProbabilityAnalysis:
    """Build a minimal consistent MatchProbabilityAnalysis fixture."""
    mat: List[List[float]] = [[0.0] * 11 for _ in range(11)]
    p_underdog = max(0.0, 1.0 - p_blowout - p_one_goal)
    if p_h >= p_a:
        mat[2][0] = p_blowout
        mat[1][0] = p_one_goal
        mat[1][1] = p_underdog
    else:
        mat[0][2] = p_blowout
        mat[0][1] = p_one_goal
        mat[1][1] = p_underdog

    tg: Dict[int, float] = {
        0: 0.05,
        1: max(0.0, 0.45 - p_over25 / 2.0),
        2: max(0.0, 0.50 - p_over25 / 2.0),
        3: p_over25 * 0.55,
        4: p_over25 * 0.30,
        5: p_over25 * 0.15,
    }
    return MatchProbabilityAnalysis(
        event_id=event_id,
        match_name=match_name,
        kickoff_time=datetime(2026, 11, 21, 14, 30, tzinfo=timezone.utc),
        model_params=ModelParameters(mu=2.5, s=0.5, phi=0.1, delta=0.05),
        diagnostics=SolverDiagnostics(
            success=True,
            weighted_dist=0.001,
            tail_mass=0.001,
            norm_error=0.0,
            max_euro_dev_pp=0.1,
        ),
        expected_goals=ExpectedGoals(home=1.5, away=1.0, total=2.5, diff=0.5),
        score_matrix_11x11=mat,
        derived_1x2={"H": p_h, "D": p_d, "A": p_a},
        derived_total_goals=tg,
        derived_btts={"yes": 0.5, "no": 0.5},
        full_joint_distribution={(i, j): mat[i][j] for i in range(11) for j in range(11) if mat[i][j] > 0},
    )


def test_tier_routing_four_v12_bands() -> None:
    anchor = _make_analysis("e1", "Parma vs Roma", 0.08, 0.13, 0.79, 0.66, 0.58, 0.21)
    marginal = _make_analysis("e1m", "Inter vs Torino", 0.665, 0.195, 0.140, 0.54, 0.42, 0.24)
    mid = _make_analysis("e2", "Newcastle vs Arsenal", 0.16, 0.23, 0.61, 0.56, 0.37, 0.24)
    bal = _make_analysis("e3", "Getafe vs Betis", 0.38, 0.30, 0.32, 0.42, 0.15, 0.23)

    r_anchor = evaluate_match_decision(anchor, MatchFeatureContext(league_code="I1"))
    r_marg = evaluate_match_decision(marginal, MatchFeatureContext(league_code="I1"))
    r_mid = evaluate_match_decision(mid, MatchFeatureContext(league_code="E0"))
    r_bal = evaluate_match_decision(bal, MatchFeatureContext(league_code="SP1"))

    assert r_anchor.tier == "strong_anchor"
    assert r_marg.tier == "marginal_favorite"
    assert r_mid.tier == "anti_blowout_zone"
    assert r_bal.tier == "balanced_chaos"
    assert r_anchor.fav_side == "away"
    assert r_mid.model_anti_blowout_prob == pytest.approx(0.63, abs=1e-6)


def test_tie_breaker_ranks_sp1_low_total_above_d1_high_total_when_probs_close() -> None:
    sp1_match = _make_analysis("sp1", "Valencia vs Villarreal", 0.58, 0.23, 0.19, p_over25=0.46, p_blowout=0.37, p_one_goal=0.25)
    d1_match = _make_analysis("d1", "Frankfurt vs Hoffenheim", 0.58, 0.22, 0.20, p_over25=0.64, p_blowout=0.36, p_one_goal=0.27)

    ranked = rank_candidates_for_summary(
        [d1_match, sp1_match],
        contexts={
            "sp1": MatchFeatureContext(league_code="SP1", fav_sot_diff_5_advantage=-1.5),
            "d1": MatchFeatureContext(league_code="D1", fav_sot_diff_5_advantage=2.0),
        },
    )

    anti = ranked["anti_blowouts"]
    assert len(anti) == 2
    assert anti[0].event_id == "sp1"
    assert anti[1].event_id == "d1"
    # SP1 gets +2.0 (low O/U) + 1.5 (SP1) + 1.0 (underdog SoT) + 0.5 (home mid-fav) = +5.0
    assert anti[0].anti_blowout_score == pytest.approx(5.0)
    assert "Preferred anti-blowout" in anti[0].direction_verdict
    # D1 gets -2.0 (high O/U) - 1.5 (D1) - 0.5 (fav SoT) + 0.5 (home mid-fav) = -3.5
    assert anti[1].anti_blowout_score == pytest.approx(-3.5)
    assert "High blowout risk" in anti[1].direction_verdict
    assert anti[1].prune_totals_and_scores is True
    assert anti[0].prune_totals_and_scores is False

    # High base anti-blowout prob (>=68%) with headwind gets nuanced caution instead of blanket drop
    d1_thick = _make_analysis("d1_thick", "Schalke vs Stuttgart", 0.24, 0.24, 0.52, p_over25=0.64, p_blowout=0.30, p_one_goal=0.22)
    r_thick = evaluate_match_decision(d1_thick, MatchFeatureContext(league_code="D1"))
    assert "Strong base probability despite structural headwind" in r_thick.direction_verdict


def test_post_intl_break_is_retired_to_zero_weight_in_v12() -> None:
    mid_e0 = _make_analysis("m1", "Brighton vs Spurs", 0.24, 0.24, 0.52, p_over25=0.52, p_blowout=0.30, p_one_goal=0.22)
    r_normal = evaluate_match_decision(mid_e0, MatchFeatureContext(league_code="E0", is_post_intl_break=False))
    r_intl = evaluate_match_decision(mid_e0, MatchFeatureContext(league_code="E0", is_post_intl_break=True))

    assert r_intl.anti_blowout_score == pytest.approx(r_normal.anti_blowout_score)
    assert r_intl.prune_totals_and_scores is False
    assert any("zero-weighted" in s for s in r_intl.feature_reasons)


def test_format_module6_summary_renders_all_sections() -> None:
    m1 = _make_analysis("e1", "Parma vs Roma", 0.08, 0.13, 0.79, 0.66, 0.58, 0.21)
    m2 = _make_analysis("e2", "Frankfurt vs Hoffenheim", 0.16, 0.23, 0.61, 0.62, 0.37, 0.24)
    ranked = rank_candidates_for_summary(
        [m1, m2],
        contexts={
            "e1": MatchFeatureContext(league_code="I1"),
            "e2": MatchFeatureContext(league_code="D1"),
        },
    )
    md = format_module6_summary(ranked)
    assert "### Module 6: Feature-Driven Decision Overlay & Tie-Breaker" in md
    assert "Anchor #1" in md
    assert "Anti-Blowout #1" in md
    assert "PRUNE Totals/CS" in md
    assert "Parma vs Roma" in md
    assert "Frankfurt vs Hoffenheim" in md
