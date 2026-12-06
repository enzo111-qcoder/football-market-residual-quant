"""Tier 2: Boundary & Corner Cases E2E Test Suite.

Validates strict edge conditions, extreme numerical values, and domain boundaries:
- Category 1: Time Freshness & Drift Boundaries (-2s, 900s, kickoff bounds)
- Category 2: Decimal Odds & Numerical Edge Cases (1.000, 1.001, sub-unitary, inf, NaN)
- Category 3: Handicap Line & Pairing Boundaries (0.0 scratch, quarter-steps, 0.3 non-quarter, shallow 0.5)
- Category 4: Match Analysis Parameter & Truncation Boundaries (extreme mu, s, phi, delta)
- Category 5: Score Mapping & Partition Boundaries (SXDS 0:0 even, JQS 6 vs 7+, BF 3:3 vs 4:4)
- Category 6: Terminal Ticket Schema & Boundary Violations (cross-play, cross-match, vocabulary, stakes)

Requirement: >=5 test cases per category (>=30 tests total).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

SRC_DIR = Path(__file__).resolve().parents[2] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from beidan.common.types import (  # noqa: E402
    CleansedMatchMarket,
    ErrorCode,
    MarketValidationError,
    TerminalTicket,
)

# Reuse fixture helper from tier 1
from tests.e2e.test_tier1_feature import (  # noqa: E402
    make_valid_raw_event,
)


# ============================================================================
# Category 1: Time Freshness & Drift Boundaries
# ============================================================================


def test_tier2_freshness_exact_lower_boundary_accepted():
    """Exact negative drift boundary: age == -2.000s must be accepted."""
    pytest.importorskip("beidan.data_prep", reason="Milestone 1 required")
    from beidan.data_prep.agent import DataPrepAgent

    agent = DataPrepAgent()
    # received = 13:52:34, market_update = 13:52:36 -> age = -2.0s
    payload, received = make_valid_raw_event(
        received_at_str="2026-11-16T13:52:34.000000Z",
        market_update_str="2026-11-16T13:52:36.000000Z",
    )
    result = agent.cleanse_event(payload, received_at=received)
    assert isinstance(result, CleansedMatchMarket)
    assert abs(result.age_seconds - (-2.0)) < 1e-4


def test_tier2_freshness_negative_drift_past_boundary_rejected():
    """Negative drift exceeding boundary: age == -2.001s must be 100% rejected."""
    pytest.importorskip("beidan.data_prep", reason="Milestone 1 required")
    from beidan.data_prep.agent import DataPrepAgent

    agent = DataPrepAgent()
    payload, received = make_valid_raw_event(
        received_at_str="2026-11-16T13:52:33.999000Z",
        market_update_str="2026-11-16T13:52:36.000000Z",  # age = -2.001s
    )
    with pytest.raises(MarketValidationError) as exc:
        agent.cleanse_event(payload, received_at=received)
    assert exc.value.code == ErrorCode.NEGATIVE_DRIFT_EXCEEDED.value


def test_tier2_freshness_exact_upper_boundary_accepted():
    """Exact staleness boundary: age == 900.000s must be accepted."""
    pytest.importorskip("beidan.data_prep", reason="Milestone 1 required")
    from beidan.data_prep.agent import DataPrepAgent

    agent = DataPrepAgent()
    # received = 14:07:36, market_update = 13:52:36 -> age = 900.0s
    payload, received = make_valid_raw_event(
        received_at_str="2026-11-16T14:07:36.000000Z",
        market_update_str="2026-11-16T13:52:36.000000Z",
    )
    result = agent.cleanse_event(payload, received_at=received)
    assert isinstance(result, CleansedMatchMarket)
    assert abs(result.age_seconds - 900.0) < 1e-4


def test_tier2_freshness_stale_market_past_boundary_rejected():
    """Stale market exceeding boundary: age == 900.001s must be 100% rejected."""
    pytest.importorskip("beidan.data_prep", reason="Milestone 1 required")
    from beidan.data_prep.agent import DataPrepAgent

    agent = DataPrepAgent()
    payload, received = make_valid_raw_event(
        received_at_str="2026-11-16T14:07:36.001000Z",
        market_update_str="2026-11-16T13:52:36.000000Z",  # age = 900.001s
    )
    with pytest.raises(MarketValidationError) as exc:
        agent.cleanse_event(payload, received_at=received)
    assert exc.value.code == ErrorCode.STALE_MARKET_UPDATE.value


def test_tier2_freshness_market_update_at_kickoff_rejected():
    """Quote updated exactly at or after scheduled kickoff must be rejected."""
    pytest.importorskip("beidan.data_prep", reason="Milestone 1 required")
    from beidan.data_prep.agent import DataPrepAgent

    agent = DataPrepAgent()
    # market_update == kickoff (17:00:00Z), received is 0.5s before kickoff (age = -0.5s within [-2, 900])
    payload, received = make_valid_raw_event(
        market_update_str="2026-11-16T17:00:00.000Z",
        kickoff_str="2026-11-16T17:00:00.000Z",
        received_at_str="2026-11-16T16:59:59.500Z",
    )
    with pytest.raises(MarketValidationError) as exc:
        agent.cleanse_event(payload, received_at=received)
    assert exc.value.code == ErrorCode.POST_KICKOFF_MARKET.value


def test_tier2_freshness_receipt_at_kickoff_rejected():
    """API payload received at or after kickoff must be rejected."""
    pytest.importorskip("beidan.data_prep", reason="Milestone 1 required")
    from beidan.data_prep.agent import DataPrepAgent

    agent = DataPrepAgent()
    # market_update = 16:59:00Z (valid), but received = 17:00:00Z (kickoff)
    payload, received = make_valid_raw_event(
        market_update_str="2026-11-16T16:59:00Z",
        kickoff_str="2026-11-16T17:00:00Z",
        received_at_str="2026-11-16T17:00:00Z",
    )
    with pytest.raises(MarketValidationError) as exc:
        agent.cleanse_event(payload, received_at=received)
    assert exc.value.code == ErrorCode.POST_KICKOFF_RECEIPT.value


# ============================================================================
# Category 2: Decimal Odds & Numerical Edge Cases
# ============================================================================


def test_tier2_odds_exact_lower_bound_rejected():
    """Decimal price == 1.000 must be rejected with INVALID_DECIMAL_ODDS."""
    pytest.importorskip("beidan.data_prep", reason="Milestone 1 required")
    from beidan.data_prep.agent import DataPrepAgent

    agent = DataPrepAgent()
    payload, received = make_valid_raw_event(h2h_prices=(1.000, 15.0, 30.0))
    with pytest.raises(MarketValidationError) as exc:
        agent.cleanse_event(payload, received_at=received)
    assert exc.value.code == ErrorCode.INVALID_DECIMAL_ODDS.value


def test_tier2_odds_sub_unitary_rejected():
    """Decimal price < 1.000 (e.g. 0.95) must be rejected with INVALID_DECIMAL_ODDS."""
    pytest.importorskip("beidan.data_prep", reason="Milestone 1 required")
    from beidan.data_prep.agent import DataPrepAgent

    agent = DataPrepAgent()
    payload, received = make_valid_raw_event(btts_prices=(0.95, 2.50))
    with pytest.raises(MarketValidationError) as exc:
        agent.cleanse_event(payload, received_at=received)
    assert exc.value.code == ErrorCode.INVALID_DECIMAL_ODDS.value


def test_tier2_odds_just_above_lower_bound_accepted():
    """Decimal price == 1.001 is strictly > 1.0 and must be accepted."""
    pytest.importorskip("beidan.data_prep", reason="Milestone 1 required")
    from beidan.data_prep.agent import DataPrepAgent

    agent = DataPrepAgent()
    payload, received = make_valid_raw_event(h2h_prices=(1.001, 20.0, 50.0))
    result = agent.cleanse_event(payload, received_at=received)
    assert isinstance(result, CleansedMatchMarket)
    assert result.h2h_quotes[0].price == 1.001


def test_tier2_odds_infinity_rejected():
    """Positive infinite decimal odds must be rejected."""
    pytest.importorskip("beidan.data_prep", reason="Milestone 1 required")
    from beidan.data_prep.agent import DataPrepAgent

    agent = DataPrepAgent()
    payload, received = make_valid_raw_event(h2h_prices=(float("inf"), 3.5, 4.0))
    with pytest.raises(MarketValidationError) as exc:
        agent.cleanse_event(payload, received_at=received)
    assert exc.value.code == ErrorCode.INVALID_DECIMAL_ODDS.value


def test_tier2_odds_nan_rejected():
    """NaN decimal odds must be rejected."""
    pytest.importorskip("beidan.data_prep", reason="Milestone 1 required")
    from beidan.data_prep.agent import DataPrepAgent

    agent = DataPrepAgent()
    payload, received = make_valid_raw_event(btts_prices=(float("nan"), 1.95))
    with pytest.raises(MarketValidationError) as exc:
        agent.cleanse_event(payload, received_at=received)
    assert exc.value.code == ErrorCode.INVALID_DECIMAL_ODDS.value


def test_tier2_odds_boolean_rejected():
    """Boolean price value (e.g. True) must be rejected."""
    pytest.importorskip("beidan.data_prep", reason="Milestone 1 required")
    from beidan.data_prep.agent import DataPrepAgent

    agent = DataPrepAgent()
    payload, received = make_valid_raw_event()
    # Inject boolean True
    payload["bookmakers"][0]["markets"][0]["outcomes"][0]["price"] = True
    with pytest.raises(MarketValidationError) as exc:
        agent.cleanse_event(payload, received_at=received)
    assert exc.value.code == ErrorCode.INVALID_DECIMAL_ODDS.value


# ============================================================================
# Category 3: Handicap Line & Pairing Boundaries
# ============================================================================


def test_tier2_lines_scratch_line_accepted():
    """Handicap point == 0.0 (scratch line) is valid quarter multiple."""
    pytest.importorskip("beidan.data_prep", reason="Milestone 1 required")
    from beidan.data_prep.agent import DataPrepAgent

    agent = DataPrepAgent()
    payload, received = make_valid_raw_event(ah_line=0.0)
    result = agent.cleanse_event(payload, received_at=received)
    assert any(q.point == 0.0 for q in result.spread_quotes)


def test_tier2_lines_quarter_step_boundaries():
    """Lines on -0.75, +1.25, -2.5 must all satisfy quarter step invariant."""
    pytest.importorskip("beidan.data_prep", reason="Milestone 1 required")
    from beidan.data_prep.agent import DataPrepAgent

    agent = DataPrepAgent()
    for line in (-0.75, 1.25, -2.5):
        payload, received = make_valid_raw_event(ah_line=line)
        result = agent.cleanse_event(payload, received_at=received)
        assert any(abs(q.point - line) < 1e-9 for q in result.spread_quotes)


def test_tier2_lines_non_quarter_steps_rejected():
    """Lines with non-quarter steps (0.1, 0.3, 0.33, 1.15) must be rejected."""
    pytest.importorskip("beidan.data_prep", reason="Milestone 1 required")
    from beidan.data_prep.agent import DataPrepAgent

    agent = DataPrepAgent()
    for bad_line in (0.1, 0.3, 0.33, 1.15):
        payload, received = make_valid_raw_event(ah_line=bad_line)
        with pytest.raises(MarketValidationError) as exc:
            agent.cleanse_event(payload, received_at=received)
        assert exc.value.code == ErrorCode.NON_QUARTER_GOAL_LINE.value


def test_tier2_lines_shallow_boundary_classification():
    """AH lines with |L| <= 0.5 must be tagged shallow; > 0.5 not shallow."""
    pytest.importorskip("beidan.data_prep", reason="Milestone 1 required")
    from beidan.data_prep.agent import DataPrepAgent

    agent = DataPrepAgent()
    # 0.5 is shallow boundary
    payload, received = make_valid_raw_event(ah_line=-0.5)
    result = agent.cleanse_event(payload, received_at=received)
    for q in result.spread_quotes:
        if abs(q.point) <= 0.5:
            assert q.is_shallow is True

    # 0.75 is outside shallow boundary
    payload2, received2 = make_valid_raw_event(ah_line=-0.75)
    result2 = agent.cleanse_event(payload2, received_at=received2)
    for q in result2.spread_quotes:
        if abs(q.point) == 0.75:
            assert q.is_shallow is False


def test_tier2_lines_unpaired_home_leg_rejected():
    """Home AH leg missing Away counterpart must be rejected."""
    pytest.importorskip("beidan.data_prep", reason="Milestone 1 required")
    from beidan.data_prep.agent import DataPrepAgent

    agent = DataPrepAgent()
    payload, received = make_valid_raw_event()
    # Remove away outcome from spreads
    for m in payload["bookmakers"][0]["markets"]:
        if m["key"] == "spreads":
            m["outcomes"] = [o for o in m["outcomes"] if o["name"] == "Germany"]

    with pytest.raises(MarketValidationError) as exc:
        agent.cleanse_event(payload, received_at=received)
    assert exc.value.code == ErrorCode.UNPAIRED_AH_LINE.value


def test_tier2_lines_unpaired_over_leg_rejected():
    """Over leg missing Under counterpart must be rejected."""
    pytest.importorskip("beidan.data_prep", reason="Milestone 1 required")
    from beidan.data_prep.agent import DataPrepAgent

    agent = DataPrepAgent()
    payload, received = make_valid_raw_event()
    for m in payload["bookmakers"][0]["markets"]:
        if m["key"] == "totals":
            m["outcomes"] = [o for o in m["outcomes"] if o["name"] == "Over"]

    with pytest.raises(MarketValidationError) as exc:
        agent.cleanse_event(payload, received_at=received)
    assert exc.value.code == ErrorCode.UNPAIRED_OU_LINE.value


# ============================================================================
# Category 4: Match Analysis Parameter & Truncation Boundaries
# ============================================================================


def test_tier2_analysis_extreme_high_mu():
    """Extreme high scoring expectation mu = 7.5 must satisfy tail mass < 1e-8 at MAX_T=80."""
    pytest.importorskip("beidan.match_analysis", reason="Milestone 2 required")
    from beidan.match_analysis.model import compute_joint_distribution

    p_matrix, total_pmf = compute_joint_distribution(mu=7.5, s=0.5, phi=0.01, delta=0.0, max_t=80)
    assert p_matrix.shape == (81, 81)
    # Remaining tail beyond 80
    omitted_tail = 1.0 - total_pmf.sum()
    assert omitted_tail < 1e-8


def test_tier2_analysis_extreme_low_mu():
    """Extreme low scoring match mu = 0.3 must concentrate mass on 0:0 with exact normalization."""
    pytest.importorskip("beidan.match_analysis", reason="Milestone 2 required")
    from beidan.match_analysis.model import compute_joint_distribution

    p_matrix, total_pmf = compute_joint_distribution(mu=0.3, s=0.5, phi=0.05, delta=0.2, max_t=80)
    assert abs(p_matrix.sum() - 1.0) < 1e-10
    # 0:0 should have highest probability
    assert p_matrix[0, 0] > 0.65


def test_tier2_analysis_extreme_home_skew():
    """Extreme home favorite s = 0.98 must yield home win probability > 90%."""
    pytest.importorskip("beidan.match_analysis", reason="Milestone 2 required")
    from beidan.match_analysis.model import compute_joint_distribution

    p_matrix, _ = compute_joint_distribution(mu=3.0, s=0.98, phi=0.02, delta=0.0, max_t=80)
    home_win_prob = sum(p_matrix[h, a] for h in range(81) for a in range(81) if h > a)
    away_win_prob = sum(p_matrix[h, a] for h in range(81) for a in range(81) if h < a)
    assert home_win_prob > 0.90
    assert away_win_prob < 0.01


def test_tier2_analysis_extreme_away_skew():
    """Extreme away favorite s = 0.02 must yield away win probability > 90%."""
    pytest.importorskip("beidan.match_analysis", reason="Milestone 2 required")
    from beidan.match_analysis.model import compute_joint_distribution

    p_matrix, _ = compute_joint_distribution(mu=3.0, s=0.02, phi=0.02, delta=0.0, max_t=80)
    away_win_prob = sum(p_matrix[h, a] for h in range(81) for a in range(81) if h < a)
    home_win_prob = sum(p_matrix[h, a] for h in range(81) for a in range(81) if h > a)
    assert away_win_prob > 0.90
    assert home_win_prob < 0.01


def test_tier2_analysis_poisson_transition():
    """Degenerate phi < 1e-6 must smoothly transition to Poisson without numerical errors."""
    pytest.importorskip("beidan.match_analysis", reason="Milestone 2 required")
    from beidan.match_analysis.model import compute_joint_distribution

    p_matrix_poisson, _ = compute_joint_distribution(mu=2.5, s=0.55, phi=1e-8, delta=0.0, max_t=80)
    assert abs(p_matrix_poisson.sum() - 1.0) < 1e-10


def test_tier2_analysis_draw_tilt_extremes():
    """Draw tilt delta = 2.0 (strong draw preference) vs -2.0 (strong split preference)."""
    pytest.importorskip("beidan.match_analysis", reason="Milestone 2 required")
    from beidan.match_analysis.model import compute_joint_distribution

    p_high_draw, _ = compute_joint_distribution(mu=2.5, s=0.5, phi=0.02, delta=2.0, max_t=80)
    p_low_draw, _ = compute_joint_distribution(mu=2.5, s=0.5, phi=0.02, delta=-2.0, max_t=80)

    draw_high = sum(p_high_draw[k, k] for k in range(81))
    draw_low = sum(p_low_draw[k, k] for k in range(81))
    assert draw_high > draw_low


# ============================================================================
# Category 5: Score Mapping & Partition Boundaries
# ============================================================================


def test_tier2_mapping_sxds_boundary_zero_goals():
    """Official Rule: Total 0 goals is strictly classified as 下双 (0 < 3, 0 is even)."""
    pytest.importorskip("beidan.betting_rec", reason="Milestone 3 required")
    from beidan.betting_rec.mapper import map_scoreline_to_sxds

    assert map_scoreline_to_sxds(0, 0) == "下双"


def test_tier2_mapping_sxds_boundary_two_to_three():
    """Boundary transition: Total 2 -> 下双, Total 3 odd -> 上单."""
    pytest.importorskip("beidan.betting_rec", reason="Milestone 3 required")
    from beidan.betting_rec.mapper import map_scoreline_to_sxds

    assert map_scoreline_to_sxds(1, 1) == "下双"  # total 2, even < 3
    assert map_scoreline_to_sxds(2, 0) == "下双"  # total 2, even < 3
    assert map_scoreline_to_sxds(2, 1) == "上单"  # total 3, odd >= 3
    assert map_scoreline_to_sxds(1, 2) == "上单"  # total 3, odd >= 3


def test_tier2_mapping_sxds_boundary_four_goals():
    """Total 4 goals -> 上双 (4 >= 3, 4 is even)."""
    pytest.importorskip("beidan.betting_rec", reason="Milestone 3 required")
    from beidan.betting_rec.mapper import map_scoreline_to_sxds

    assert map_scoreline_to_sxds(3, 1) == "上双"
    assert map_scoreline_to_sxds(2, 2) == "上双"


def test_tier2_mapping_jqs_boundary_six_to_seven():
    """Boundary transition for Play 43: Total 6 -> discrete 6, Total 7 -> 7+."""
    pytest.importorskip("beidan.betting_rec", reason="Milestone 3 required")
    from beidan.betting_rec.mapper import map_total_goals_to_jqs

    assert map_total_goals_to_jqs(6) == "6"
    assert map_total_goals_to_jqs(7) == "7+"
    assert map_total_goals_to_jqs(9) == "7+"


def test_tier2_mapping_bf_residual_and_explicit():
    """Play 45 Score mapping boundaries: explicit vs 其它 categories."""
    pytest.importorskip("beidan.betting_rec", reason="Milestone 3 required")
    from beidan.betting_rec.mapper import map_scoreline_to_bf

    # Explicit options
    assert map_scoreline_to_bf(3, 3) == "3:3"
    assert map_scoreline_to_bf(2, 1) == "2:1"
    assert map_scoreline_to_bf(1, 4) == "1:4"

    # Residuals
    assert map_scoreline_to_bf(4, 4) == "平其它"  # draw with h >= 4
    assert map_scoreline_to_bf(5, 5) == "平其它"
    assert map_scoreline_to_bf(5, 0) == "胜其它"  # home win not in explicit 9
    assert map_scoreline_to_bf(4, 3) == "胜其它"
    assert map_scoreline_to_bf(1, 5) == "负其它"  # away win not in explicit 9
    assert map_scoreline_to_bf(0, 5) == "负其它"


# ============================================================================
# Category 6: Terminal Ticket Schema & Boundary Violations
# ============================================================================


def test_tier2_ticket_cross_play_mixing_rejected():
    """Terminal Ticket Validator must reject mixing Play 41 and 42 options."""
    pytest.importorskip("beidan.betting_rec", reason="Milestone 3 required")
    from beidan.betting_rec.ticket import validate_terminal_ticket

    ticket = TerminalTicket(
        event_id="e1",
        match_name="Match",
        play_code="41",
        play_name="胜平负",
        selection_type="DUAL",
        selected_options=["3", "上双"],  # Illegal mix
        model_probabilities={"3": 0.5, "上双": 0.3},
        total_coverage=0.8,
        ticket_notation="Invalid",
    )
    assert validate_terminal_ticket(ticket) is False


def test_tier2_ticket_empty_selection_rejected():
    """Terminal Ticket Validator must reject tickets with empty selections."""
    pytest.importorskip("beidan.betting_rec", reason="Milestone 3 required")
    from beidan.betting_rec.ticket import validate_terminal_ticket

    ticket = TerminalTicket(
        event_id="e1",
        match_name="Match",
        play_code="41",
        play_name="胜平负",
        selection_type="SINGLE",
        selected_options=[],
        model_probabilities={},
        total_coverage=0.0,
        ticket_notation="Invalid",
    )
    assert validate_terminal_ticket(ticket) is False


def test_tier2_ticket_excess_selections_rejected():
    """Terminal Ticket Validator must reject single-ticket containing >2 selections."""
    pytest.importorskip("beidan.betting_rec", reason="Milestone 3 required")
    from beidan.betting_rec.ticket import validate_terminal_ticket

    ticket = TerminalTicket(
        event_id="e1",
        match_name="Match",
        play_code="41",
        play_name="胜平负",
        selection_type="TRIPLE",
        selected_options=["3", "1", "0"],
        model_probabilities={"3": 0.5, "1": 0.3, "0": 0.2},
        total_coverage=1.0,
        ticket_notation="Invalid",
    )
    assert validate_terminal_ticket(ticket) is False


def test_tier2_ticket_invalid_play_code_rejected():
    """Terminal Ticket Validator must reject unsupported play codes (e.g. 44)."""
    pytest.importorskip("beidan.betting_rec", reason="Milestone 3 required")
    from beidan.betting_rec.ticket import validate_terminal_ticket

    ticket = TerminalTicket(
        event_id="e1",
        match_name="Match",
        play_code="44",  # Unsupported in core 4 single plays
        play_name="半全场",
        selection_type="SINGLE",
        selected_options=["胜胜"],
        model_probabilities={"胜胜": 0.3},
        total_coverage=0.3,
        ticket_notation="Invalid",
    )
    assert validate_terminal_ticket(ticket) is False


def test_tier2_ticket_invalid_option_vocabulary_rejected():
    """Terminal Ticket Validator must reject invalid option vocabulary."""
    pytest.importorskip("beidan.betting_rec", reason="Milestone 3 required")
    from beidan.betting_rec.ticket import validate_terminal_ticket

    # "大球" is not in SXDS vocabulary {"上单", "上双", "下单", "下双"}
    ticket = TerminalTicket(
        event_id="e1",
        match_name="Match",
        play_code="42",
        play_name="上下盘单双",
        selection_type="SINGLE",
        selected_options=["大球"],
        model_probabilities={"大球": 0.5},
        total_coverage=0.5,
        ticket_notation="Invalid",
    )
    assert validate_terminal_ticket(ticket) is False


def test_tier2_ticket_stake_unit_mismatch_rejected():
    """Terminal Ticket Validator must reject stake and unit count inconsistencies."""
    pytest.importorskip("beidan.betting_rec", reason="Milestone 3 required")
    from beidan.betting_rec.ticket import validate_terminal_ticket

    # Dual selection with unit_count=1 or stake_cny=2 is invalid
    ticket = TerminalTicket(
        event_id="e1",
        match_name="Match",
        play_code="41",
        play_name="胜平负",
        selection_type="DUAL",
        selected_options=["3", "1"],
        model_probabilities={"3": 0.5, "1": 0.3},
        total_coverage=0.8,
        ticket_notation="Invalid",
        unit_count=1,  # Mismatch: dual should be 2 units
        stake_cny=2,   # Mismatch: dual should be 4 CNY
    )
    assert validate_terminal_ticket(ticket) is False
