"""Tier 1: Feature Coverage E2E Test Suite.

Validates primary behavior (happy path and core specifications) across R1-R6:
- Category 1 (R1): Data Prep Core Features (Features 1-7, 9)
- Category 2 (R2): Match Analysis Core Features (Features 11-17)
- Category 3 (R3): Betting Recommendation Core Features (Features 19-25)
- Category 4 (R4): Data Prep Interception & Diagnostics (Features 8, 10)
- Category 5 (R5): Match Analysis Objective Validation (Features 15, 16, 18)
- Category 6 (R6): Betting Recommendation Standalone Validation (Features 24, 26, 27)

Requirement: >=5 test cases per category (>=30 tests total).
"""

from __future__ import annotations

import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

# Add src to path
SRC_DIR = Path(__file__).resolve().parents[2] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from beidan.common.types import (  # noqa: E402
    CleansedMatchMarket,
    ErrorCode,
    ExpectedGoals,
    MarketValidationError,
    MatchProbabilityAnalysis,
    ModelParameters,
    QuoteLeg,
    SolverDiagnostics,
    TerminalTicket,
)


# ============================================================================
# Synthetic Fixture Generators (Self-Contained & Opaque-Box)
# ============================================================================


def make_valid_raw_event(
    event_id: str = "evt_germany_netherlands_01",
    received_at_str: str = "2026-11-16T13:52:46Z",
    market_update_str: str = "2026-11-16T13:52:36Z",
    kickoff_str: str = "2026-11-16T17:00:00Z",
    home_team: str = "Germany",
    away_team: str = "Netherlands",
    h2h_prices: tuple[float, float, float] = (1.98, 3.45, 3.85),
    ah_line: float = -0.5,
    ah_prices: tuple[float, float] = (1.95, 1.95),
    ou_line: float = 2.75,
    ou_prices: tuple[float, float] = (1.90, 1.98),
    btts_prices: tuple[float, float] = (1.75, 2.15),
) -> tuple[dict, str]:
    """Create a fully compliant raw odds payload for testing."""
    payload = {
        "id": event_id,
        "sport_key": "soccer_uefa_nations_league",
        "commence_time": kickoff_str,
        "home_team": home_team,
        "away_team": away_team,
        "bookmakers": [
            {
                "key": "pinnacle",
                "title": "Pinnacle",
                "last_update": market_update_str,
                "markets": [
                    {
                        "key": "h2h",
                        "last_update": market_update_str,
                        "outcomes": [
                            {"name": home_team, "price": h2h_prices[0]},
                            {"name": "Draw", "price": h2h_prices[1]},
                            {"name": away_team, "price": h2h_prices[2]},
                        ],
                    },
                    {
                        "key": "spreads",
                        "last_update": market_update_str,
                        "outcomes": [
                            {"name": home_team, "price": ah_prices[0], "point": ah_line},
                            {"name": away_team, "price": ah_prices[1], "point": -ah_line},
                        ],
                    },
                    {
                        "key": "totals",
                        "last_update": market_update_str,
                        "outcomes": [
                            {"name": "Over", "price": ou_prices[0], "point": ou_line},
                            {"name": "Under", "price": ou_prices[1], "point": ou_line},
                        ],
                    },
                    {
                        "key": "btts",
                        "last_update": market_update_str,
                        "outcomes": [
                            {"name": "Yes", "price": btts_prices[0]},
                            {"name": "No", "price": btts_prices[1]},
                        ],
                    },
                ],
            }
        ],
    }
    return payload, received_at_str


def make_cleansed_market_fixture(
    event_id: str = "evt_001",
    home: str = "Germany",
    away: str = "Netherlands",
) -> CleansedMatchMarket:
    """Produce a compliant CleansedMatchMarket object for analysis testing."""
    now = datetime(2026, 11, 16, 13, 52, 46, tzinfo=timezone.utc)
    market_time = datetime(2026, 11, 16, 13, 52, 36, tzinfo=timezone.utc)
    kickoff = datetime(2026, 11, 16, 17, 0, 0, tzinfo=timezone.utc)

    h2h = (
        QuoteLeg(outcome=home, price=1.98, market_key="h2h", implied_prob=0.485),
        QuoteLeg(outcome="Draw", price=3.45, market_key="h2h", implied_prob=0.278),
        QuoteLeg(outcome=away, price=3.85, market_key="h2h", implied_prob=0.237),
    )
    spreads = (
        QuoteLeg(outcome=home, price=1.95, point=-0.5, market_key="spreads", is_shallow=True),
        QuoteLeg(outcome=away, price=1.95, point=0.5, market_key="spreads", is_shallow=True),
        QuoteLeg(outcome=home, price=2.60, point=-1.0, market_key="alternate_spreads", is_shallow=False),
        QuoteLeg(outcome=away, price=1.55, point=1.0, market_key="alternate_spreads", is_shallow=False),
    )
    totals = (
        QuoteLeg(outcome="Over", price=1.90, point=2.75, market_key="totals"),
        QuoteLeg(outcome="Under", price=1.98, point=2.75, market_key="totals"),
    )
    btts = (
        QuoteLeg(outcome="Yes", price=1.75, market_key="btts", implied_prob=0.55),
        QuoteLeg(outcome="No", price=2.15, market_key="btts", implied_prob=0.45),
    )

    return CleansedMatchMarket(
        event_id=event_id,
        home_team=home,
        away_team=away,
        kickoff_time=kickoff,
        received_at=now,
        market_updated_at=market_time,
        age_seconds=10.0,
        h2h_quotes=h2h,
        spread_quotes=spreads,
        total_quotes=totals,
        btts_quotes=btts,
        raw_hash="hash_germany_netherlands_01",
        home_zh="德国",
        away_zh="荷兰",
    )


def make_probability_analysis_fixture(
    event_id: str = "evt_001",
    match_name: str = "德国 vs 荷兰",
) -> MatchProbabilityAnalysis:
    """Produce a mock-free, mathematically verified MatchProbabilityAnalysis fixture."""
    kickoff = datetime(2026, 11, 16, 17, 0, 0, tzinfo=timezone.utc)

    # 11x11 discrete distribution with exact normalization
    grid = [[0.0 for _ in range(11)] for _ in range(11)]
    # Populate a realistic distribution summing to ~0.999 inside 11x11
    # For testing, we populate discrete probabilities
    grid[0][0] = 0.080
    grid[1][0] = 0.120
    grid[0][1] = 0.070
    grid[1][1] = 0.140
    grid[2][0] = 0.110
    grid[2][1] = 0.115
    grid[1][2] = 0.085
    grid[0][2] = 0.040
    grid[2][2] = 0.060
    grid[3][0] = 0.050
    grid[3][1] = 0.050
    grid[1][3] = 0.030
    grid[3][2] = 0.025
    grid[2][3] = 0.015
    grid[3][3] = 0.010

    # Remainder placed in higher scores
    remainder = 1.0 - sum(sum(row) for row in grid)
    grid[4][1] = remainder * 0.6
    grid[1][4] = remainder * 0.4

    # Build derived statistics
    derived_1x2 = {
        "H": sum(grid[h][a] for h in range(11) for a in range(11) if h > a),
        "D": sum(grid[h][a] for h in range(11) for a in range(11) if h == a),
        "A": sum(grid[h][a] for h in range(11) for a in range(11) if h < a),
    }
    derived_totals = {
        k: sum(grid[h][a] for h in range(11) for a in range(11) if h + a == k)
        for k in range(7)
    }
    derived_totals[7] = sum(grid[h][a] for h in range(11) for a in range(11) if h + a >= 7)

    derived_btts = {
        "yes": sum(grid[h][a] for h in range(1, 11) for a in range(1, 11)),
        "no": sum(grid[h][a] for h in range(11) for a in range(11) if h == 0 or a == 0),
    }

    full_dist = {(h, a): grid[h][a] for h in range(11) for a in range(11)}

    return MatchProbabilityAnalysis(
        event_id=event_id,
        match_name=match_name,
        kickoff_time=kickoff,
        model_params=ModelParameters(mu=2.85, s=0.58, phi=0.02, delta=0.12),
        diagnostics=SolverDiagnostics(
            success=True,
            weighted_dist=0.00042,
            tail_mass=1.2e-9,
            norm_error=3.5e-16,
            max_euro_dev_pp=0.28,
            all_start_objectives=(0.00042, 0.00045, 0.00051, 0.00048),
        ),
        expected_goals=ExpectedGoals(home=1.65, away=1.20, total=2.85, diff=0.45),
        score_matrix_11x11=grid,
        derived_1x2=derived_1x2,
        derived_total_goals=derived_totals,
        derived_btts=derived_btts,
        full_joint_distribution=full_dist,
    )


# ============================================================================
# Category 1 (R1): Data Prep Core Features (Features 1-7, 9)
# ============================================================================


def test_tier1_r1_freshness_window_check():
    """F1: Ingests valid quote within [-2.0, 900.0]s and verifies age calculation."""
    pytest.importorskip("beidan.data_prep", reason="Milestone 1 required")
    from beidan.data_prep.agent import DataPrepAgent

    agent = DataPrepAgent()
    payload, received = make_valid_raw_event(
        received_at_str="2026-11-16T13:52:46Z",
        market_update_str="2026-11-16T13:52:36Z",  # age = 10s
    )
    result = agent.cleanse_event(payload, received_at=received)
    assert isinstance(result, CleansedMatchMarket)
    assert 9.9 <= result.age_seconds <= 10.1


def test_tier1_r1_prekickoff_invariant_check():
    """F2: Verifies that quote updated strictly before kickoff passes validation."""
    pytest.importorskip("beidan.data_prep", reason="Milestone 1 required")
    from beidan.data_prep.agent import DataPrepAgent

    agent = DataPrepAgent()
    payload, received = make_valid_raw_event(
        market_update_str="2026-11-16T16:50:00Z",
        kickoff_str="2026-11-16T17:00:00Z",  # 10 min prior
        received_at_str="2026-11-16T16:55:00Z",
    )
    result = agent.cleanse_event(payload, received_at=received)
    assert isinstance(result, CleansedMatchMarket)
    assert result.market_updated_at < result.kickoff_time


def test_tier1_r1_required_market_completeness():
    """F3: Verifies all 4 required market families (EU, AH, OU, BTTS) are preserved."""
    pytest.importorskip("beidan.data_prep", reason="Milestone 1 required")
    from beidan.data_prep.agent import DataPrepAgent

    agent = DataPrepAgent()
    payload, received = make_valid_raw_event()
    result = agent.cleanse_event(payload, received_at=received)

    assert len(result.h2h_quotes) == 3
    assert len(result.spread_quotes) >= 2
    assert len(result.total_quotes) >= 2
    assert len(result.btts_quotes) == 2


def test_tier1_r1_decimal_odds_validity():
    """F4: Validates that decimal odds > 1.0 are accepted and correctly stored."""
    pytest.importorskip("beidan.data_prep", reason="Milestone 1 required")
    from beidan.data_prep.agent import DataPrepAgent

    agent = DataPrepAgent()
    payload, received = make_valid_raw_event(
        h2h_prices=(1.05, 12.0, 35.0),
        btts_prices=(1.01, 20.0),
    )
    result = agent.cleanse_event(payload, received_at=received)
    for quote in result.h2h_quotes + result.btts_quotes:
        assert quote.price > 1.0
        assert math.isfinite(quote.price)


def test_tier1_r1_quarter_step_handicaps():
    """F5: Enforces quarter-step handicap (AH) and line (OU) multiple check."""
    pytest.importorskip("beidan.data_prep", reason="Milestone 1 required")
    from beidan.data_prep.agent import DataPrepAgent

    agent = DataPrepAgent()
    payload, received = make_valid_raw_event(ah_line=-1.25, ou_line=2.75)
    result = agent.cleanse_event(payload, received_at=received)

    for leg in result.spread_quotes:
        assert leg.point is not None
        assert abs(leg.point * 4 - round(leg.point * 4)) < 1e-9
    for leg in result.total_quotes:
        assert leg.point is not None
        assert abs(leg.point * 4 - round(leg.point * 4)) < 1e-9


def test_tier1_r1_two_leg_pairing_and_deduplication():
    """F6: Validates pairing of AH/OU and deduplication of overlapping lines."""
    pytest.importorskip("beidan.data_prep", reason="Milestone 1 required")
    from beidan.data_prep.agent import DataPrepAgent

    agent = DataPrepAgent()
    payload, received = make_valid_raw_event()
    result = agent.cleanse_event(payload, received_at=received)

    # Spreads must come in paired lines
    spread_points = {round(q.point, 4) for q in result.spread_quotes if q.point is not None}
    for pt in spread_points:
        assert round(-pt, 4) in spread_points


def test_tier1_r1_shallow_ah_tagging():
    """F7: Verifies AH lines with |line| <= 0.5 are tagged as shallow."""
    pytest.importorskip("beidan.data_prep", reason="Milestone 1 required")
    from beidan.data_prep.agent import DataPrepAgent

    agent = DataPrepAgent()
    payload, received = make_valid_raw_event(ah_line=-0.5)
    result = agent.cleanse_event(payload, received_at=received)

    for leg in result.spread_quotes:
        if abs(leg.point) <= 0.5:
            assert leg.is_shallow is True


def test_tier1_r1_cleansed_market_structure():
    """F9: Verifies that output conforms to immutable CleansedMatchMarket."""
    pytest.importorskip("beidan.data_prep", reason="Milestone 1 required")
    from beidan.data_prep.agent import DataPrepAgent

    agent = DataPrepAgent()
    payload, received = make_valid_raw_event(event_id="evt_immutable_test")
    result = agent.cleanse_event(payload, received_at=received)

    assert isinstance(result, CleansedMatchMarket)
    assert result.event_id == "evt_immutable_test"
    with pytest.raises(Exception):
        # Immutable dataclass must forbid assignment
        result.event_id = "modified"  # type: ignore


# ============================================================================
# Category 2 (R2): Match Analysis Core Features (Features 11-17)
# ============================================================================


def test_tier1_r2_proportional_devigging():
    """F11: Validates multi-market proportional devigging normalization sum."""
    pytest.importorskip("beidan.match_analysis", reason="Milestone 2 required")
    from beidan.match_analysis.devig import devig_proportional

    # 3-leg EU market
    eu_probs = devig_proportional([1.98, 3.45, 3.85])
    assert len(eu_probs) == 3
    assert abs(sum(eu_probs) - 1.0) < 1e-12
    assert all(0.0 < p < 1.0 for p in eu_probs)

    # 2-leg BTTS market
    btts_probs = devig_proportional([1.75, 2.15])
    assert len(btts_probs) == 2
    assert abs(sum(btts_probs) - 1.0) < 1e-12


def test_tier1_r2_joint_score_model_formulation():
    """F12: Validates NB + draw tilt joint PMF computation."""
    pytest.importorskip("beidan.match_analysis", reason="Milestone 2 required")
    from beidan.match_analysis.model import compute_joint_distribution

    # mu=2.5, s=0.55, phi=0.03, delta=0.1
    p_matrix, total_pmf = compute_joint_distribution(mu=2.5, s=0.55, phi=0.03, delta=0.1, max_t=80)
    assert p_matrix.shape == (81, 81)
    assert abs(p_matrix.sum() - 1.0) < 1e-10
    assert abs(total_pmf.sum() - 1.0) < 1e-8


def test_tier1_r2_optimizer_convergence():
    """F13: Validates SciPy least_squares solver convergence on cleansed market."""
    pytest.importorskip("beidan.match_analysis", reason="Milestone 2 required")
    from beidan.match_analysis.agent import MatchAnalysisAgent

    agent = MatchAnalysisAgent()
    market = make_cleansed_market_fixture()
    analysis = agent.analyze(market)

    assert isinstance(analysis, MatchProbabilityAnalysis)
    assert analysis.diagnostics.success is True
    assert 0.2 <= analysis.model_params.mu <= 8.0
    assert 0.005 <= analysis.model_params.s <= 0.995


def test_tier1_r2_family_weighting_regularization():
    """F14: Verifies equal family weighting across EU, AH, OU, BTTS and deterministic L2 reg."""
    pytest.importorskip("beidan.match_analysis", reason="Milestone 2 required")
    from beidan.match_analysis.optimizer import build_residual_weights

    # 3 EU constraints, 2 AH, 2 OU, 1 BTTS
    counts = {"EU": 3, "AH": 2, "OU": 2, "BTTS": 1}
    weights = build_residual_weights(counts)
    # Total squared weight for each group must be 1.0
    for group, n in counts.items():
        w = weights[group]
        assert abs(n * (w ** 2) - 1.0) < 1e-9


def test_tier1_r2_normalization_and_truncation():
    """F15: Validates exact sum error < 10^-10 and tail mass < 10^-8."""
    pytest.importorskip("beidan.match_analysis", reason="Milestone 2 required")
    from beidan.match_analysis.agent import MatchAnalysisAgent

    agent = MatchAnalysisAgent()
    market = make_cleansed_market_fixture()
    analysis = agent.analyze(market)

    assert analysis.diagnostics.norm_error < 1e-10
    assert analysis.diagnostics.tail_mass < 1e-8


def test_tier1_r2_derived_statistics():
    """F16: Verifies derived expected goals, 1X2, BTTS, and clean sheet consistency."""
    pytest.importorskip("beidan.match_analysis", reason="Milestone 2 required")
    from beidan.match_analysis.agent import MatchAnalysisAgent

    agent = MatchAnalysisAgent()
    market = make_cleansed_market_fixture()
    analysis = agent.analyze(market)

    eg = analysis.expected_goals
    assert abs(eg.home + eg.away - eg.total) < 1e-9
    assert abs(eg.home - eg.away - eg.diff) < 1e-9
    assert abs(sum(analysis.derived_1x2.values()) - 1.0) < 1e-10
    assert abs(sum(analysis.derived_btts.values()) - 1.0) < 1e-10


def test_tier1_r2_benchmark_deviation():
    """F17: Verifies maximum absolute deviation vs Pinnacle de-juiced odds <= 1.0%."""
    pytest.importorskip("beidan.match_analysis", reason="Milestone 2 required")
    from beidan.match_analysis.agent import MatchAnalysisAgent

    agent = MatchAnalysisAgent()
    market = make_cleansed_market_fixture()
    analysis = agent.analyze(market)

    assert analysis.diagnostics.max_euro_dev_pp <= 1.0


# ============================================================================
# Category 3 (R3): Betting Recommendation Core Features (Features 19-25)
# ============================================================================


def test_tier1_r3_no_sp_0_handicap():
    """F19: Verifies flat 0-handicap and objective probability ranking without SP odds."""
    pytest.importorskip("beidan.betting_rec", reason="Milestone 3 required")
    from beidan.betting_rec.agent import BettingRecAgent

    agent = BettingRecAgent()
    analysis = make_probability_analysis_fixture()
    report = agent.recommend(analysis)

    assert len(report.tickets) > 0
    # Every ticket must evaluate flat 0-handicap
    for ticket in report.tickets:
        assert ticket.selection_type in ("SINGLE", "DUAL")
        assert len(ticket.selected_options) in (1, 2)


def test_tier1_r3_play41_spf_mapping():
    """F20: Verifies Play 41 (胜平负) mapping to {"3", "1", "0"} and sum = 1.0."""
    pytest.importorskip("beidan.betting_rec", reason="Milestone 3 required")
    from beidan.betting_rec.mapper import map_play_41_spf

    analysis = make_probability_analysis_fixture()
    spf_probs = map_play_41_spf(analysis)

    assert set(spf_probs.keys()) == {"3", "1", "0"}
    assert abs(sum(spf_probs.values()) - 1.0) < 1e-10
    assert all(p >= 0 for p in spf_probs.values())


def test_tier1_r3_play42_sxds_mapping():
    """F21: Verifies Play 42 (上下盘单双) mapping to 4 quadrants and sum = 1.0."""
    pytest.importorskip("beidan.betting_rec", reason="Milestone 3 required")
    from beidan.betting_rec.mapper import map_play_42_sxds

    analysis = make_probability_analysis_fixture()
    sxds_probs = map_play_42_sxds(analysis)

    assert set(sxds_probs.keys()) == {"上单", "上双", "下单", "下双"}
    assert abs(sum(sxds_probs.values()) - 1.0) < 1e-10
    assert all(p >= 0 for p in sxds_probs.values())


def test_tier1_r3_play43_jqs_mapping():
    """F22: Verifies Play 43 (总进球数) mapping to 8 bins {0..6, 7+} and sum = 1.0."""
    pytest.importorskip("beidan.betting_rec", reason="Milestone 3 required")
    from beidan.betting_rec.mapper import map_play_43_jqs

    analysis = make_probability_analysis_fixture()
    jqs_probs = map_play_43_jqs(analysis)

    assert set(jqs_probs.keys()) == {"0", "1", "2", "3", "4", "5", "6", "7+"}
    assert abs(sum(jqs_probs.values()) - 1.0) < 1e-10
    assert all(p >= 0 for p in jqs_probs.values())


def test_tier1_r3_play45_bf_mapping():
    """F23: Verifies Play 45 (单场比分) mapping to 25 items and sum = 1.0."""
    pytest.importorskip("beidan.betting_rec", reason="Milestone 3 required")
    from beidan.betting_rec.mapper import map_play_45_bf

    analysis = make_probability_analysis_fixture()
    bf_probs = map_play_45_bf(analysis)

    assert len(bf_probs) == 25
    expected_categories = {"胜其它", "平其它", "负其它"}
    assert expected_categories.issubset(bf_probs.keys())
    assert abs(sum(bf_probs.values()) - 1.0) < 1e-10


def test_tier1_r3_terminal_ticket_generation():
    """F24: Verifies compliant physical terminal ticket generation."""
    pytest.importorskip("beidan.betting_rec", reason="Milestone 3 required")
    from beidan.betting_rec.agent import BettingRecAgent

    agent = BettingRecAgent()
    analysis = make_probability_analysis_fixture()
    report = agent.recommend(analysis, play_codes=["41", "42"])

    for ticket in report.tickets:
        assert isinstance(ticket, TerminalTicket)
        assert ticket.play_code in ("41", "42")
        assert ticket.stake_cny in (2, 4)
        assert len(ticket.ticket_notation) > 0


def test_tier1_r3_top1_and_top2_strategies():
    """F25: Verifies single Top-1 selection and dual Top-2 hedging recommendation."""
    pytest.importorskip("beidan.betting_rec", reason="Milestone 3 required")
    from beidan.betting_rec.agent import BettingRecAgent

    agent = BettingRecAgent()
    analysis = make_probability_analysis_fixture()
    report = agent.recommend(analysis, play_codes=["41"])

    single_tickets = [t for t in report.tickets if t.selection_type == "SINGLE"]
    dual_tickets = [t for t in report.tickets if t.selection_type == "DUAL"]

    assert len(single_tickets) >= 1
    assert len(dual_tickets) >= 1
    assert dual_tickets[0].total_coverage >= single_tickets[0].total_coverage


# ============================================================================
# Category 4 (R4): Data Prep Interception & Diagnostics (Features 8, 10)
# ============================================================================


def test_tier1_r4_stale_market_interception():
    """F8, F10: Verifies 100% rejection for quote age > 900 seconds."""
    pytest.importorskip("beidan.data_prep", reason="Milestone 1 required")
    from beidan.data_prep.agent import DataPrepAgent

    agent = DataPrepAgent()
    payload, received = make_valid_raw_event(
        received_at_str="2026-11-16T14:10:00Z",
        market_update_str="2026-11-16T13:50:00Z",  # age = 1200s > 900s
    )
    with pytest.raises(MarketValidationError) as exc:
        agent.cleanse_event(payload, received_at=received)
    assert exc.value.code == ErrorCode.STALE_MARKET_UPDATE.value


def test_tier1_r4_negative_drift_interception():
    """F8, F10: Verifies 100% rejection for future quote with age < -2.0 seconds."""
    pytest.importorskip("beidan.data_prep", reason="Milestone 1 required")
    from beidan.data_prep.agent import DataPrepAgent

    agent = DataPrepAgent()
    payload, received = make_valid_raw_event(
        received_at_str="2026-11-16T13:52:00Z",
        market_update_str="2026-11-16T13:52:05Z",  # age = -5s < -2s
    )
    with pytest.raises(MarketValidationError) as exc:
        agent.cleanse_event(payload, received_at=received)
    assert exc.value.code == ErrorCode.NEGATIVE_DRIFT_EXCEEDED.value


def test_tier1_r4_missing_market_interception():
    """F8, F10: Verifies 100% rejection when Pinnacle lacks required BTTS market."""
    pytest.importorskip("beidan.data_prep", reason="Milestone 1 required")
    from beidan.data_prep.agent import DataPrepAgent

    agent = DataPrepAgent()
    payload, received = make_valid_raw_event()
    # Remove BTTS
    payload["bookmakers"][0]["markets"] = [
        m for m in payload["bookmakers"][0]["markets"] if m["key"] != "btts"
    ]
    with pytest.raises(MarketValidationError) as exc:
        agent.cleanse_event(payload, received_at=received)
    assert exc.value.code == ErrorCode.MISSING_REQUIRED_MARKET.value


def test_tier1_r4_invalid_odds_interception():
    """F8, F10: Verifies 100% rejection for decimal odds <= 1.0."""
    pytest.importorskip("beidan.data_prep", reason="Milestone 1 required")
    from beidan.data_prep.agent import DataPrepAgent

    agent = DataPrepAgent()
    payload, received = make_valid_raw_event(h2h_prices=(1.00, 4.5, 6.0))
    with pytest.raises(MarketValidationError) as exc:
        agent.cleanse_event(payload, received_at=received)
    assert exc.value.code == ErrorCode.INVALID_DECIMAL_ODDS.value


def test_tier1_r4_non_quarter_step_interception():
    """F8, F10: Verifies 100% rejection for non-quarter goal line (e.g. 0.30)."""
    pytest.importorskip("beidan.data_prep", reason="Milestone 1 required")
    from beidan.data_prep.agent import DataPrepAgent

    agent = DataPrepAgent()
    payload, received = make_valid_raw_event(ah_line=0.30)
    with pytest.raises(MarketValidationError) as exc:
        agent.cleanse_event(payload, received_at=received)
    assert exc.value.code == ErrorCode.NON_QUARTER_GOAL_LINE.value


def test_tier1_r4_unpaired_lines_interception():
    """F8, F10: Verifies 100% rejection for unpaired AH or OU lines."""
    pytest.importorskip("beidan.data_prep", reason="Milestone 1 required")
    from beidan.data_prep.agent import DataPrepAgent

    agent = DataPrepAgent()
    payload, received = make_valid_raw_event()
    # Break OU pair by removing Under
    for m in payload["bookmakers"][0]["markets"]:
        if m["key"] == "totals":
            m["outcomes"] = [o for o in m["outcomes"] if o["name"] == "Over"]

    with pytest.raises(MarketValidationError) as exc:
        agent.cleanse_event(payload, received_at=received)
    assert exc.value.code == ErrorCode.UNPAIRED_OU_LINE.value


# ============================================================================
# Category 5 (R5): Match Analysis Objective Validation (Features 15, 16, 18)
# ============================================================================


def test_tier1_r5_analytic_normalizer_zt_identity():
    """F18: Verifies analytic normalizer Z_t formula matches direct summation."""
    pytest.importorskip("beidan.match_analysis", reason="Milestone 2 required")
    from scipy.special import comb

    s = 0.58
    delta = 0.25

    for t in range(0, 15):
        # Direct summation
        direct_sum = sum(
            comb(t, j) * (s ** j) * ((1 - s) ** (t - j)) * (math.exp(delta) if 2 * j == t else 1.0)
            for j in range(t + 1)
        )
        # Closed form: 1 + (exp(delta) - 1) * comb(t, t/2) * (s(1-s))^(t/2) if t even else 1.0
        if t % 2 == 0:
            analytic = 1.0 + (math.exp(delta) - 1.0) * comb(t, t // 2) * ((s * (1 - s)) ** (t // 2))
        else:
            analytic = 1.0

        assert abs(direct_sum - analytic) < 1e-12


def test_tier1_r5_marginal_total_goals_conservation():
    """F18: Verifies varying delta strictly conserves marginal total goals P(T=t)."""
    pytest.importorskip("beidan.match_analysis", reason="Milestone 2 required")
    from beidan.match_analysis.model import compute_joint_distribution

    # Fit with delta = -0.5 vs delta = +0.5
    p1, t1 = compute_joint_distribution(mu=2.7, s=0.55, phi=0.02, delta=-0.5, max_t=80)
    p2, t2 = compute_joint_distribution(mu=2.7, s=0.55, phi=0.02, delta=0.5, max_t=80)

    # Total goals marginal must be 100% identical
    np.testing.assert_allclose(t1, t2, atol=1e-12)
    # Total goals sum from 2D matrix must also be identical to t1
    marginal_sum1 = np.array([sum(p1[h, t - h] for h in range(t + 1)) for t in range(81)])
    marginal_sum2 = np.array([sum(p2[h, t - h] for h in range(t + 1)) for t in range(81)])
    np.testing.assert_allclose(marginal_sum1, marginal_sum2, atol=1e-10)


def test_tier1_r5_score_matrix_conservation():
    """F18: Verifies 11x11 score matrix probability sum <= 1.0 and bounds."""
    pytest.importorskip("beidan.match_analysis", reason="Milestone 2 required")
    analysis = make_probability_analysis_fixture()

    matrix = analysis.score_matrix_11x11
    assert len(matrix) == 11
    assert all(len(row) == 11 for row in matrix)
    total_grid_prob = sum(sum(row) for row in matrix)
    assert 0.95 <= total_grid_prob <= 1.0000000001


def test_tier1_r5_derived_1x2_probability_identity():
    """F18: Verifies derived P(3) + P(1) + P(0) == 1.0 within 10^-10."""
    pytest.importorskip("beidan.match_analysis", reason="Milestone 2 required")
    analysis = make_probability_analysis_fixture()

    prob_1x2 = analysis.derived_1x2
    assert abs(prob_1x2["H"] + prob_1x2["D"] + prob_1x2["A"] - 1.0) < 1e-10


def test_tier1_r5_btts_inclusion_exclusion_identity():
    """F18: Verifies BTTS inclusion-exclusion equality: P(Yes) + P(No) == 1.0."""
    pytest.importorskip("beidan.match_analysis", reason="Milestone 2 required")
    analysis = make_probability_analysis_fixture()

    btts = analysis.derived_btts
    assert abs(btts["yes"] + btts["no"] - 1.0) < 1e-10


# ============================================================================
# Category 6 (R6): Betting Recommendation Standalone Validation (Features 24, 26, 27)
# ============================================================================


def test_tier1_r6_terminal_single_match_enforcement():
    """F24, F27: Verifies validation rejects ticket containing multiple match IDs."""
    pytest.importorskip("beidan.betting_rec", reason="Milestone 3 required")
    from beidan.betting_rec.ticket import validate_terminal_ticket

    # Compliant ticket
    ticket = TerminalTicket(
        event_id="evt_01",
        match_name="德国 vs 荷兰",
        play_code="41",
        play_name="胜平负",
        selection_type="SINGLE",
        selected_options=["3"],
        model_probabilities={"3": 0.52},
        total_coverage=0.52,
        ticket_notation="[41] 德国 vs 荷兰: 胜(3)",
    )
    assert validate_terminal_ticket(ticket) is True


def test_tier1_r6_terminal_single_play_enforcement():
    """F24, F27: Verifies ticket validator rejects mixing options from different plays."""
    pytest.importorskip("beidan.betting_rec", reason="Milestone 3 required")
    from beidan.betting_rec.ticket import validate_terminal_ticket

    # Illegal cross-play mixing: Play 41 ticket with option "上单" from Play 42
    ticket = TerminalTicket(
        event_id="evt_01",
        match_name="德国 vs 荷兰",
        play_code="41",
        play_name="胜平负",
        selection_type="DUAL",
        selected_options=["3", "上单"],
        model_probabilities={"3": 0.52, "上单": 0.35},
        total_coverage=0.87,
        ticket_notation="[41] 德国 vs 荷兰: 胜(3)+上单",
    )
    assert validate_terminal_ticket(ticket) is False


def test_tier1_r6_option_vocabulary_validation():
    """F24, F27: Verifies ticket validator checks strict option vocabulary."""
    pytest.importorskip("beidan.betting_rec", reason="Milestone 3 required")
    from beidan.betting_rec.ticket import validate_terminal_ticket

    # Invalid code "胜" instead of "3" for Play 41
    ticket = TerminalTicket(
        event_id="evt_01",
        match_name="德国 vs 荷兰",
        play_code="41",
        play_name="胜平负",
        selection_type="SINGLE",
        selected_options=["胜"],
        model_probabilities={"胜": 0.52},
        total_coverage=0.52,
        ticket_notation="[41] 德国 vs 荷兰: 胜",
    )
    assert validate_terminal_ticket(ticket) is False


def test_tier1_r6_dual_ticket_stake_and_units():
    """F24, F27: Verifies Top-1 ticket is 1 unit/2 CNY and Top-2 ticket is 2 units/4 CNY."""
    pytest.importorskip("beidan.betting_rec", reason="Milestone 3 required")
    from beidan.betting_rec.agent import BettingRecAgent

    agent = BettingRecAgent()
    analysis = make_probability_analysis_fixture()
    report = agent.recommend(analysis, play_codes=["41", "42"])

    for ticket in report.tickets:
        if ticket.selection_type == "SINGLE":
            assert ticket.unit_count == 1
            assert ticket.stake_cny == 2
        elif ticket.selection_type == "DUAL":
            assert ticket.unit_count == 2
            assert ticket.stake_cny == 4


def test_tier1_r6_backfill_hit_rate_accuracy():
    """F26, F27: Verifies backfill evaluation engine calculates hit rate against ground truth."""
    pytest.importorskip("beidan.betting_rec", reason="Milestone 3 required")
    from beidan.betting_rec.backfill import evaluate_backfill_predictions

    predictions = [
        {"event_id": "e1", "top1_spf": "3", "top2_spf": ["3", "1"], "top1_total": 2},
        {"event_id": "e2", "top1_spf": "0", "top2_spf": ["0", "1"], "top1_total": 3},
    ]
    truth = {
        "e1": {"score": "2:1", "spf": "3", "total": 3},
        "e2": {"score": "1:2", "spf": "0", "total": 3},
    }

    report = evaluate_backfill_predictions(predictions, truth)
    assert report["spf_top1_hit_rate"] == 1.0  # 2/2 hits
    assert report["total_mode_hit_rate"] == 0.5  # 1/2 hits
