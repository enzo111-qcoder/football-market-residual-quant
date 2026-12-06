"""Standalone verification test suite for Betting Recommendation Agent (M3 / R3 & R6).

Test Cases:
- TC-BET-01: Terminal ticket schema, field typing, and option validation.
- TC-BET-02: Play 41 (胜平负) mapping and probability conservation.
- TC-BET-03: Play 42 (上下盘单双) mapping (0:0 strictly 下双, Upper/Lower boundary at 3).
- TC-BET-04: Play 43 (总进球数) mapping (7+ tail aggregation, boundary at 6/7).
- TC-BET-05: Play 45 (单场比分) mapping (25 discrete items partition full probability mass < 1e-10).
- TC-BET-06: Strict single-match, independent play enforcement (no cross-play parlay).
- TC-BET-07: Top-1 modal and Top-2 dual hedging generation (units, stakes, entropy audit).
- TC-BET-08: Historical batch backfill evaluation (2026-11-16 & 2026-11-17 hit rates & coverage).
- TC-BET-09: Deterministic repeatability across multiple runs.
- TC-BET-10: Error handling on corrupted/invalid probability distributions.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import pytest

from beidan.common.types import (
    ExpectedGoals,
    MatchProbabilityAnalysis,
    ModelParameters,
    SolverDiagnostics,
    TerminalTicket,
)
from beidan.betting_rec.agent import BettingRecAgent
from beidan.betting_rec.backfill import (
    evaluate_backfill_predictions,
    evaluate_batch_backfill,
)
from beidan.betting_rec.mapper import (
    EXPLICIT_AWAY_SCORES,
    EXPLICIT_DRAW_SCORES,
    EXPLICIT_HOME_SCORES,
    PLAY_41_OPTIONS,
    PLAY_42_OPTIONS,
    PLAY_43_OPTIONS,
    PLAY_45_OPTIONS,
    map_play_41_spf,
    map_play_42_sxds,
    map_play_43_jqs,
    map_play_45_bf,
    map_scoreline_to_bf,
    map_scoreline_to_spf,
    map_scoreline_to_sxds,
    map_total_goals_to_jqs,
)
from beidan.betting_rec.ticket import (
    PLAY_CODE_MAP,
    validate_terminal_ticket,
)


# ============================================================================
# Test Fixtures
# ============================================================================


def make_synthetic_probability_analysis(
    event_id: str = "evt_germany_netherlands",
    match_name: str = "德国 vs 荷兰",
    p_h: float = 0.52,
    p_d: float = 0.26,
    p_a: float = 0.22,
) -> MatchProbabilityAnalysis:
    """Create a strictly normalized synthetic MatchProbabilityAnalysis fixture."""
    # Build 11x11 score matrix where scores sum to 1.0 and match p_h, p_d, p_a
    grid: List[List[float]] = [[0.0] * 11 for _ in range(11)]
    # Distribute home wins
    grid[1][0] = p_h * 0.40
    grid[2][0] = p_h * 0.30
    grid[2][1] = p_h * 0.20
    grid[3][1] = p_h * 0.10
    # Distribute draws
    grid[0][0] = p_d * 0.30
    grid[1][1] = p_d * 0.50
    grid[2][2] = p_d * 0.20
    # Distribute away wins
    grid[0][1] = p_a * 0.50
    grid[1][2] = p_a * 0.30
    grid[0][2] = p_a * 0.20

    full_dist: Dict[Tuple[int, int], float] = {
        (h, a): grid[h][a]
        for h in range(11)
        for a in range(11)
        if grid[h][a] > 0
    }

    derived_totals: Dict[int, float] = {}
    for (h, a), prob in full_dist.items():
        t = h + a
        bin_idx = min(t, 7)
        derived_totals[bin_idx] = derived_totals.get(bin_idx, 0.0) + prob
    for k in range(8):
        derived_totals.setdefault(k, 0.0)

    derived_btts = {
        "yes": sum(p for (h, a), p in full_dist.items() if h > 0 and a > 0),
        "no": sum(p for (h, a), p in full_dist.items() if h == 0 or a == 0),
    }

    return MatchProbabilityAnalysis(
        event_id=event_id,
        match_name=match_name,
        kickoff_time=datetime(2026, 11, 17, 3, 45, tzinfo=timezone.utc),
        model_params=ModelParameters(mu=2.8, s=0.55, phi=0.15, delta=0.05),
        diagnostics=SolverDiagnostics(
            success=True,
            weighted_dist=0.001,
            tail_mass=1e-9,
            norm_error=1e-12,
            max_euro_dev_pp=0.4,
        ),
        expected_goals=ExpectedGoals(home=1.65, away=1.15, total=2.80, diff=0.50),
        score_matrix_11x11=grid,
        derived_1x2={"H": p_h, "D": p_d, "A": p_a},
        derived_total_goals=derived_totals,
        derived_btts=derived_btts,
        full_joint_distribution=full_dist,
    )


# ============================================================================
# TC-BET-01: Terminal Ticket Schema and Option Validation
# ============================================================================


def test_tc_bet_01_valid_ticket_schema():
    """TC-BET-01: Valid terminal tickets across all 4 plays (SINGLE & DUAL) pass validation."""
    analysis = make_synthetic_probability_analysis()
    agent = BettingRecAgent()
    report = agent.recommend(analysis, play_codes=["41", "42", "43", "45"], include_dual=True)

    assert len(report.tickets) == 8  # 4 plays * 2 (SINGLE + DUAL)
    for ticket in report.tickets:
        assert isinstance(ticket, TerminalTicket)
        assert validate_terminal_ticket(ticket) is True
        assert ticket.play_code in PLAY_CODE_MAP
        assert ticket.play_name == PLAY_CODE_MAP[ticket.play_code]
        assert ticket.selection_type in ("SINGLE", "DUAL")
        if ticket.selection_type == "SINGLE":
            assert len(ticket.selected_options) == 1
            assert ticket.unit_count == 1
            assert ticket.stake_cny == 2
        else:
            assert len(ticket.selected_options) == 2
            assert ticket.unit_count == 2
            assert ticket.stake_cny == 4


def test_tc_bet_01_invalid_ticket_rejections():
    """TC-BET-01: Terminal ticket validator strictly rejects non-compliant attributes."""
    # 1. Non-TerminalTicket object
    assert validate_terminal_ticket({"play_code": "41"}) is False

    # 2. Unsupported play code
    ticket_invalid_code = TerminalTicket(
        event_id="e1", match_name="M", play_code="44", play_name="半全场",
        selection_type="SINGLE", selected_options=["胜胜"],
        model_probabilities={"胜胜": 0.3}, total_coverage=0.3, ticket_notation="N",
    )
    assert validate_terminal_ticket(ticket_invalid_code) is False

    # 3. Mismatched play name
    ticket_name_mismatch = TerminalTicket(
        event_id="e1", match_name="M", play_code="41", play_name="总进球数",
        selection_type="SINGLE", selected_options=["3"],
        model_probabilities={"3": 0.5}, total_coverage=0.5, ticket_notation="N",
    )
    assert validate_terminal_ticket(ticket_name_mismatch) is False

    # 4. Multi-match parlay attempt in event_id
    ticket_multi_match = TerminalTicket(
        event_id="e1,e2", match_name="M", play_code="41", play_name="胜平负",
        selection_type="SINGLE", selected_options=["3"],
        model_probabilities={"3": 0.5}, total_coverage=0.5, ticket_notation="N",
    )
    assert validate_terminal_ticket(ticket_multi_match) is False

    # 5. Empty event_id
    ticket_empty_id = TerminalTicket(
        event_id="", match_name="M", play_code="41", play_name="胜平负",
        selection_type="SINGLE", selected_options=["3"],
        model_probabilities={"3": 0.5}, total_coverage=0.5, ticket_notation="N",
    )
    assert validate_terminal_ticket(ticket_empty_id) is False

    # 6. Illegal selection type (e.g. TRIPLE)
    ticket_triple = TerminalTicket(
        event_id="e1", match_name="M", play_code="41", play_name="胜平负",
        selection_type="TRIPLE", selected_options=["3", "1", "0"],
        model_probabilities={"3": 0.5, "1": 0.3, "0": 0.2}, total_coverage=1.0, ticket_notation="N",
    )
    assert validate_terminal_ticket(ticket_triple) is False

    # 7. Empty selected_options
    ticket_empty_opts = TerminalTicket(
        event_id="e1", match_name="M", play_code="41", play_name="胜平负",
        selection_type="SINGLE", selected_options=[],
        model_probabilities={}, total_coverage=0.0, ticket_notation="N",
    )
    assert validate_terminal_ticket(ticket_empty_opts) is False

    # 8. Duplicate options in selection
    ticket_dup_opts = TerminalTicket(
        event_id="e1", match_name="M", play_code="41", play_name="胜平负",
        selection_type="DUAL", selected_options=["3", "3"],
        model_probabilities={"3": 0.5}, total_coverage=0.5, ticket_notation="N",
    )
    assert validate_terminal_ticket(ticket_dup_opts) is False

    # 9. Stake and unit count mismatch
    ticket_stake_mismatch = TerminalTicket(
        event_id="e1", match_name="M", play_code="41", play_name="胜平负",
        selection_type="DUAL", selected_options=["3", "1"],
        model_probabilities={"3": 0.5, "1": 0.3}, total_coverage=0.8, ticket_notation="N",
        unit_count=1, stake_cny=2,  # Should be 2 units / 4 CNY
    )
    assert validate_terminal_ticket(ticket_stake_mismatch) is False

    # 10. Invalid option vocabulary for play
    ticket_invalid_vocab = TerminalTicket(
        event_id="e1", match_name="M", play_code="42", play_name="上下盘单双",
        selection_type="SINGLE", selected_options=["大球"],
        model_probabilities={"大球": 0.5}, total_coverage=0.5, ticket_notation="N",
    )
    assert validate_terminal_ticket(ticket_invalid_vocab) is False

    # 11. Empty ticket notation
    ticket_empty_notation = TerminalTicket(
        event_id="e1", match_name="M", play_code="41", play_name="胜平负",
        selection_type="SINGLE", selected_options=["3"],
        model_probabilities={"3": 0.5}, total_coverage=0.5, ticket_notation="",
    )
    assert validate_terminal_ticket(ticket_empty_notation) is False

    # 12. NaN total coverage
    ticket_nan_coverage = TerminalTicket(
        event_id="e1", match_name="M", play_code="41", play_name="胜平负",
        selection_type="SINGLE", selected_options=["3"],
        model_probabilities={"3": 0.5}, total_coverage=float("nan"), ticket_notation="N",
    )
    assert validate_terminal_ticket(ticket_nan_coverage) is False

    # 13. Boolean unit_count
    ticket_bool_units = TerminalTicket(
        event_id="e1", match_name="M", play_code="41", play_name="胜平负",
        selection_type="SINGLE", selected_options=["3"],
        model_probabilities={"3": 0.5}, total_coverage=0.5, ticket_notation="N",
        unit_count=True, stake_cny=2,  # type: ignore[arg-type]
    )
    assert validate_terminal_ticket(ticket_bool_units) is False


# ============================================================================
# TC-BET-02: Play 41 (胜平负) Mapping and Probability Conservation
# ============================================================================


def test_tc_bet_02_play41_spf_mapping():
    """TC-BET-02: Play 41 mapping strictly conserves probability and maps to {'3', '1', '0'}."""
    analysis = make_synthetic_probability_analysis(p_h=0.55, p_d=0.25, p_a=0.20)
    spf = map_play_41_spf(analysis)

    assert set(spf.keys()) == set(PLAY_41_OPTIONS)
    assert abs(sum(spf.values()) - 1.0) < 1e-10
    assert abs(spf["3"] - 0.55) < 1e-10
    assert abs(spf["1"] - 0.25) < 1e-10
    assert abs(spf["0"] - 0.20) < 1e-10

    # Scoreline projection helper
    assert map_scoreline_to_spf(3, 1) == "3"
    assert map_scoreline_to_spf(2, 2) == "1"
    assert map_scoreline_to_spf(0, 1) == "0"


# ============================================================================
# TC-BET-03: Play 42 (上下盘单双) Mapping
# ============================================================================


def test_tc_bet_03_play42_sxds_mapping():
    """TC-BET-03: Play 42 partitions into 4 quadrants with 0:0 strictly 下双 and boundary at 3."""
    # Projection rule tests
    assert map_scoreline_to_sxds(0, 0) == "下双"  # 0 < 3, 0 is strictly even
    assert map_scoreline_to_sxds(1, 0) == "下单"  # 1 < 3, 1 is odd
    assert map_scoreline_to_sxds(0, 1) == "下单"  # 1 < 3, 1 is odd
    assert map_scoreline_to_sxds(2, 0) == "下双"  # 2 < 3, 2 is even
    assert map_scoreline_to_sxds(1, 1) == "下双"  # 2 < 3, 2 is even
    assert map_scoreline_to_sxds(0, 2) == "下双"  # 2 < 3, 2 is even
    assert map_scoreline_to_sxds(2, 1) == "上单"  # 3 >= 3, 3 is odd
    assert map_scoreline_to_sxds(3, 0) == "上单"  # 3 >= 3, 3 is odd
    assert map_scoreline_to_sxds(2, 2) == "上双"  # 4 >= 3, 4 is even
    assert map_scoreline_to_sxds(3, 1) == "上双"  # 4 >= 3, 4 is even

    # Distribution mapping test
    analysis = make_synthetic_probability_analysis()
    sxds = map_play_42_sxds(analysis)

    assert set(sxds.keys()) == set(PLAY_42_OPTIONS)
    assert abs(sum(sxds.values()) - 1.0) < 1e-10
    assert all(p >= 0 for p in sxds.values())


# ============================================================================
# TC-BET-04: Play 43 (总进球数) Mapping
# ============================================================================


def test_tc_bet_04_play43_jqs_mapping():
    """TC-BET-04: Play 43 maps discrete total goals 0..6 and aggregates 7+ tail."""
    # Projection rule tests
    assert map_total_goals_to_jqs(0) == "0"
    assert map_total_goals_to_jqs(1) == "1"
    assert map_total_goals_to_jqs(5) == "5"
    assert map_total_goals_to_jqs(6) == "6"
    assert map_total_goals_to_jqs(7) == "7+"
    assert map_total_goals_to_jqs(8) == "7+"
    assert map_total_goals_to_jqs(12) == "7+"

    with pytest.raises(ValueError):
        map_total_goals_to_jqs(-1)

    analysis = make_synthetic_probability_analysis()
    jqs = map_play_43_jqs(analysis)

    assert set(jqs.keys()) == set(PLAY_43_OPTIONS)
    assert abs(sum(jqs.values()) - 1.0) < 1e-10
    assert all(p >= 0 for p in jqs.values())


# ============================================================================
# TC-BET-05: Play 45 (单场比分) Mapping
# ============================================================================


def test_tc_bet_05_play45_bf_mapping():
    """TC-BET-05: Play 45 maps exactly 25 items and full distribution partitions to < 1e-10."""
    # Explicit options
    assert map_scoreline_to_bf(1, 0) == "1:0"
    assert map_scoreline_to_bf(2, 1) == "2:1"
    assert map_scoreline_to_bf(0, 0) == "0:0"
    assert map_scoreline_to_bf(3, 3) == "3:3"
    assert map_scoreline_to_bf(0, 2) == "0:2"
    assert map_scoreline_to_bf(1, 4) == "1:4"

    # Residuals
    assert map_scoreline_to_bf(5, 0) == "胜其它"
    assert map_scoreline_to_bf(4, 3) == "胜其它"
    assert map_scoreline_to_bf(4, 4) == "平其它"
    assert map_scoreline_to_bf(5, 5) == "平其它"
    assert map_scoreline_to_bf(0, 5) == "负其它"
    assert map_scoreline_to_bf(2, 5) == "负其它"

    analysis = make_synthetic_probability_analysis()
    bf = map_play_45_bf(analysis)

    assert len(bf) == 25
    assert set(bf.keys()) == set(PLAY_45_OPTIONS)
    assert abs(sum(bf.values()) - 1.0) < 1e-10

    # Cross-play identity checks
    p41 = map_play_41_spf(analysis)
    draw_sum_45 = sum(bf[sc] for sc in EXPLICIT_DRAW_SCORES) + bf["平其它"]
    assert abs(p41["1"] - draw_sum_45) < 1e-10

    home_sum_45 = sum(bf[sc] for sc in EXPLICIT_HOME_SCORES) + bf["胜其它"]
    assert abs(p41["3"] - home_sum_45) < 1e-10

    away_sum_45 = sum(bf[sc] for sc in EXPLICIT_AWAY_SCORES) + bf["负其它"]
    assert abs(p41["0"] - away_sum_45) < 1e-10


# ============================================================================
# TC-BET-06: No Cross-Play Parlay Enforcement
# ============================================================================


def test_tc_bet_06_no_cross_play_parlay():
    """TC-BET-06: Terminal tickets cannot mix plays or parlay across multiple matches."""
    # Mixing Play 41 and 42 options in a single ticket
    mixed_ticket = TerminalTicket(
        event_id="e1",
        match_name="Match",
        play_code="41",
        play_name="胜平负",
        selection_type="DUAL",
        selected_options=["3", "上单"],
        model_probabilities={"3": 0.5, "上单": 0.3},
        total_coverage=0.8,
        ticket_notation="Invalid Mix",
    )
    assert validate_terminal_ticket(mixed_ticket) is False

    # Mixing Play 43 and 45 options
    mixed_ticket_bf = TerminalTicket(
        event_id="e1",
        match_name="Match",
        play_code="45",
        play_name="单场比分",
        selection_type="DUAL",
        selected_options=["1:0", "3球"],
        model_probabilities={"1:0": 0.15, "3球": 0.25},
        total_coverage=0.40,
        ticket_notation="Invalid Mix",
    )
    assert validate_terminal_ticket(mixed_ticket_bf) is False


# ============================================================================
# TC-BET-07: Top-1 Modal and Top-2 Dual Hedging Generation
# ============================================================================


def test_tc_bet_07_recommendation_strategies_and_hedging():
    """TC-BET-07: Top-1 modal single ticket and Top-2 dual hedging ticket generation."""
    analysis = make_synthetic_probability_analysis(p_h=0.52, p_d=0.26, p_a=0.22)
    agent = BettingRecAgent(hedging_threshold=0.10)
    report = agent.recommend(analysis, play_codes=["41", "42"])

    single_tickets = [t for t in report.tickets if t.selection_type == "SINGLE"]
    dual_tickets = [t for t in report.tickets if t.selection_type == "DUAL"]

    assert len(single_tickets) == 2
    assert len(dual_tickets) == 2

    # Verify coverage inequality
    for s_t, d_t in zip(single_tickets, dual_tickets):
        assert d_t.total_coverage >= s_t.total_coverage
        assert s_t.selected_options[0] == d_t.selected_options[0]

    # Verify audit metrics
    audit = report.audit["play_audits"]
    assert "41" in audit
    assert audit["41"]["entropy"] > 0.0
    assert audit["41"]["confidence_gap"] == audit["41"]["top1_probability"] - audit["41"]["top2_probability"]


# ============================================================================
# TC-BET-08: Historical Batch Backfill Evaluation
# ============================================================================


def test_tc_bet_08_historical_backfill_evaluation():
    """TC-BET-08: Historical batch backfill engine accurately calculates hit rates."""
    root = Path(__file__).resolve().parents[1]
    truth_file = root / "data" / "backfill_truth" / "backfill_results.json"
    if not truth_file.exists():
        pytest.skip(f"Backfill truth file not found: {truth_file}")

    # 1. Run automated batch evaluation on 2026-11-16
    report_20261116 = evaluate_batch_backfill(
        batch_date="2026-11-16",
        truth_file=truth_file,
    )
    assert report_20261116["evaluated_matches"] == 5
    # Play 41 Top-1 hit rate is 4/5 = 80.0%
    assert abs(report_20261116["spf_top1_hit_rate"] - 0.80) < 1e-4
    assert report_20261116["spf_top2_hit_rate"] >= report_20261116["spf_top1_hit_rate"]
    assert len(report_20261116["summary_table"]) > 0

    # 2. Test multi-batch backfill evaluation with test truth mapping
    mock_predictions = [
        {"event_id": "m1", "top1_spf": "3", "top2_spf": ["3", "1"], "top1_total": 2, "top1_sxds": "下双", "top1_bf": "2:0"},
        {"event_id": "m2", "top1_spf": "0", "top2_spf": ["0", "1"], "top1_total": 3, "top1_sxds": "上单", "top1_bf": "1:2"},
        {"event_id": "m3", "top1_spf": "1", "top2_spf": ["1", "3"], "top1_total": 0, "top1_sxds": "下双", "top1_bf": "0:0"},
    ]
    mock_truth = {
        "m1": {"home": 2, "away": 0, "score": "2:0"},   # 3, total 2, 下双, 2:0 -> all hit
        "m2": {"home": 1, "away": 2, "score": "1:2"},   # 0, total 3, 上单, 1:2 -> all hit
        "m3": {"home": 1, "away": 1, "score": "1:1"},   # 1, total 2, 下双, 1:1 -> spf hit, total miss, sxds hit, bf miss
    }

    eval_result = evaluate_backfill_predictions(mock_predictions, mock_truth)
    assert eval_result["evaluated_matches"] == 3
    assert abs(eval_result["spf_top1_hit_rate"] - 1.0) < 1e-4       # 3/3 hits
    assert abs(eval_result["total_mode_hit_rate"] - (2 / 3)) < 1e-4 # 2/3 hits
    assert abs(eval_result["sxds_top1_hit_rate"] - 1.0) < 1e-4      # 3/3 hits
    assert abs(eval_result["bf_top1_hit_rate"] - (2 / 3)) < 1e-4    # 2/3 hits


# ============================================================================
# TC-BET-09: Deterministic Repeatability
# ============================================================================


def test_tc_bet_09_deterministic_repeatability():
    """TC-BET-09: Repeated recommendation executions produce bit-for-bit identical outputs."""
    analysis = make_synthetic_probability_analysis()
    agent = BettingRecAgent()

    rep1 = agent.recommend(analysis)
    rep2 = agent.recommend(analysis)

    assert len(rep1.tickets) == len(rep2.tickets)
    for t1, t2 in zip(rep1.tickets, rep2.tickets):
        assert t1.play_code == t2.play_code
        assert t1.selection_type == t2.selection_type
        assert t1.selected_options == t2.selected_options
        assert t1.ticket_notation == t2.ticket_notation
        assert abs(t1.total_coverage - t2.total_coverage) < 1e-15
        assert t1.unit_count == t2.unit_count
        assert t1.stake_cny == t2.stake_cny


# ============================================================================
# TC-BET-10: Error Handling and Boundary Resilience
# ============================================================================


def test_tc_bet_10_error_handling():
    """TC-BET-10: Robust error handling for invalid input types, corrupted probs, and unsupported plays."""
    agent = BettingRecAgent()

    # 1. Non-MatchProbabilityAnalysis input raises TypeError
    with pytest.raises(TypeError):
        agent.recommend("not_an_analysis")  # type: ignore

    # 2. Unsupported play code raises ValueError
    analysis = make_synthetic_probability_analysis()
    with pytest.raises(ValueError, match="Unsupported BeiDan play code"):
        agent.recommend(analysis, play_codes=["99"])

    # 3. Corrupted NaN probability distribution raises ValueError
    corrupted_analysis = MatchProbabilityAnalysis(
        event_id="e_nan",
        match_name="NaN vs NaN",
        kickoff_time=datetime.now(timezone.utc),
        model_params=ModelParameters(mu=2.5, s=0.5, phi=0.1, delta=0.0),
        diagnostics=SolverDiagnostics(True, 0.0, 0.0, 0.0, 0.0),
        expected_goals=ExpectedGoals(1.2, 1.3, 2.5, -0.1),
        score_matrix_11x11=[[float("nan")] * 11 for _ in range(11)],
        derived_1x2={"H": 0.5, "D": 0.3, "A": 0.2},
        derived_total_goals={},
        derived_btts={},
        full_joint_distribution={(0, 0): float("nan")},
    )
    with pytest.raises(ValueError, match="Invalid probability"):
        map_play_41_spf(corrupted_analysis)

    # 4. Negative probability raises ValueError
    neg_analysis = MatchProbabilityAnalysis(
        event_id="e_neg",
        match_name="Neg vs Neg",
        kickoff_time=datetime.now(timezone.utc),
        model_params=ModelParameters(mu=2.5, s=0.5, phi=0.1, delta=0.0),
        diagnostics=SolverDiagnostics(True, 0.0, 0.0, 0.0, 0.0),
        expected_goals=ExpectedGoals(1.2, 1.3, 2.5, -0.1),
        score_matrix_11x11=[[-0.5] * 11 for _ in range(11)],
        derived_1x2={"H": -0.5, "D": 0.8, "A": 0.7},
        derived_total_goals={},
        derived_btts={},
        full_joint_distribution={(0, 0): -0.5, (1, 0): 1.5},
    )
    with pytest.raises(ValueError, match="Invalid probability"):
        map_play_42_sxds(neg_analysis)

    # 5. Excessive drift in distribution sum raises ValueError
    drift_analysis = MatchProbabilityAnalysis(
        event_id="e_drift",
        match_name="Drift vs Drift",
        kickoff_time=datetime.now(timezone.utc),
        model_params=ModelParameters(mu=2.5, s=0.5, phi=0.1, delta=0.0),
        diagnostics=SolverDiagnostics(True, 0.0, 0.0, 0.0, 0.0),
        expected_goals=ExpectedGoals(1.2, 1.3, 2.5, -0.1),
        score_matrix_11x11=[[0.1] * 11 for _ in range(11)],
        derived_1x2={"H": 0.5, "D": 0.3, "A": 0.2},
        derived_total_goals={},
        derived_btts={},
        full_joint_distribution={(0, 0): 0.1, (1, 0): 0.2},  # Sums to 0.3 != 1.0
    )
    with pytest.raises(ValueError, match="deviates excessively"):
        map_play_45_bf(drift_analysis)
