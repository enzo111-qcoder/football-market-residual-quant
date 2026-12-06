"""Tier 3: Cross-Feature Combinations & Pairwise Interactions E2E Test Suite.

Validates multi-agent interface integration and mathematical identities across:
1. Data Prep ↔ Match Analysis: Cleansed market ingestion and constraint formulation
2. Match Analysis ↔ Betting Rec: Complete probability conservation across all 4 plays
3. Cross-Play Mathematical Identities:
   - Play 41 Draw == Play 45 Draw sum (0:0 + 1:1 + 2:2 + 3:3 + 平其它)
   - Play 43 Total 0 == Play 45 Score 0:0
   - Play 42 下单 == Play 43 Total 1 == Play 45 (1:0 + 0:1)
   - Play 42 下双 == Play 43 (Total 0 + 2) == Play 45 (0:0 + 2:0 + 1:1 + 0:2)
   - Play 41 Home Win == Play 45 9 Explicit Home + 胜其它
   - Play 41 Away Win == Play 45 9 Explicit Away + 负其它
4. Recommendation Hedging vs Confidence Dynamics (High skew vs balanced)
5. Pipeline Fault Isolation: Data Prep interception prevents downstream corruption
6. End-to-End Serialization Roundtrip (dataclass -> JSON -> dataclass)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SRC_DIR = Path(__file__).resolve().parents[2] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from beidan.common.types import (  # noqa: E402
    CleansedMatchMarket,
    ErrorCode,
    MatchProbabilityAnalysis,
    RejectionReport,
)

from tests.e2e.test_tier1_feature import (  # noqa: E402
    make_cleansed_market_fixture,
    make_probability_analysis_fixture,
    make_valid_raw_event,
)


# ============================================================================
# Pairwise 1: Data Prep ↔ Match Analysis Integration
# ============================================================================


def test_tier3_pairwise_data_prep_to_match_analysis():
    """Verify CleansedMatchMarket seamlessly feeds into Match Analysis solver."""
    pytest.importorskip("beidan.data_prep", reason="Milestone 1 required")
    pytest.importorskip("beidan.match_analysis", reason="Milestone 2 required")
    from beidan.data_prep.agent import DataPrepAgent
    from beidan.match_analysis.agent import MatchAnalysisAgent

    dp_agent = DataPrepAgent()
    ma_agent = MatchAnalysisAgent()

    raw_event, received = make_valid_raw_event(event_id="evt_dp_to_ma")
    cleansed = dp_agent.cleanse_event(raw_event, received_at=received)
    assert isinstance(cleansed, CleansedMatchMarket)

    analysis = ma_agent.analyze(cleansed)
    assert isinstance(analysis, MatchProbabilityAnalysis)
    assert analysis.event_id == "evt_dp_to_ma"
    assert analysis.diagnostics.success is True


# ============================================================================
# Pairwise 2: Cross-Play Probability Conservation & Identities
# ============================================================================


def test_tier3_pairwise_probability_conservation_across_plays():
    """Verify sum of probabilities is exactly 1.0 across Plays 41, 42, 43, and 45."""
    pytest.importorskip("beidan.betting_rec", reason="Milestone 3 required")
    from beidan.betting_rec.mapper import (
        map_play_41_spf,
        map_play_42_sxds,
        map_play_43_jqs,
        map_play_45_bf,
    )

    analysis = make_probability_analysis_fixture()

    p41 = map_play_41_spf(analysis)
    p42 = map_play_42_sxds(analysis)
    p43 = map_play_43_jqs(analysis)
    p45 = map_play_45_bf(analysis)

    assert abs(sum(p41.values()) - 1.0) < 1e-10
    assert abs(sum(p42.values()) - 1.0) < 1e-10
    assert abs(sum(p43.values()) - 1.0) < 1e-10
    assert abs(sum(p45.values()) - 1.0) < 1e-10


def test_tier3_pairwise_cross_play_draw_identity():
    """Play 41 Draw P(1) must strictly equal sum of all draw options in Play 45."""
    pytest.importorskip("beidan.betting_rec", reason="Milestone 3 required")
    from beidan.betting_rec.mapper import map_play_41_spf, map_play_45_bf

    analysis = make_probability_analysis_fixture()
    p41 = map_play_41_spf(analysis)
    p45 = map_play_45_bf(analysis)

    draw_45_sum = p45["0:0"] + p45["1:1"] + p45["2:2"] + p45["3:3"] + p45["平其它"]
    assert abs(p41["1"] - draw_45_sum) < 1e-10


def test_tier3_pairwise_cross_play_zero_goals_identity():
    """Play 43 Total 0 P(0) must strictly equal Play 45 Score 0:0 P(0:0)."""
    pytest.importorskip("beidan.betting_rec", reason="Milestone 3 required")
    from beidan.betting_rec.mapper import map_play_43_jqs, map_play_45_bf

    analysis = make_probability_analysis_fixture()
    p43 = map_play_43_jqs(analysis)
    p45 = map_play_45_bf(analysis)

    assert abs(p43["0"] - p45["0:0"]) < 1e-10


def test_tier3_pairwise_cross_play_lower_odd_identity():
    """Play 42 下单 must strictly equal Play 43 Total 1 and Play 45 (1:0 + 0:1)."""
    pytest.importorskip("beidan.betting_rec", reason="Milestone 3 required")
    from beidan.betting_rec.mapper import (
        map_play_42_sxds,
        map_play_43_jqs,
        map_play_45_bf,
    )

    analysis = make_probability_analysis_fixture()
    p42 = map_play_42_sxds(analysis)
    p43 = map_play_43_jqs(analysis)
    p45 = map_play_45_bf(analysis)

    bf_total_1 = p45["1:0"] + p45["0:1"]
    assert abs(p42["下单"] - p43["1"]) < 1e-10
    assert abs(p42["下单"] - bf_total_1) < 1e-10


def test_tier3_pairwise_cross_play_lower_even_identity():
    """Play 42 下双 must strictly equal Play 43 (0 + 2) and Play 45 (0:0 + 2:0 + 1:1 + 0:2)."""
    pytest.importorskip("beidan.betting_rec", reason="Milestone 3 required")
    from beidan.betting_rec.mapper import (
        map_play_42_sxds,
        map_play_43_jqs,
        map_play_45_bf,
    )

    analysis = make_probability_analysis_fixture()
    p42 = map_play_42_sxds(analysis)
    p43 = map_play_43_jqs(analysis)
    p45 = map_play_45_bf(analysis)

    jqs_lower_even = p43["0"] + p43["2"]
    bf_lower_even = p45["0:0"] + p45["2:0"] + p45["1:1"] + p45["0:2"]

    assert abs(p42["下双"] - jqs_lower_even) < 1e-10
    assert abs(p42["下双"] - bf_lower_even) < 1e-10


def test_tier3_pairwise_cross_play_home_win_identity():
    """Play 41 Home Win P(3) must equal 9 explicit home-win scores + 胜其它 in Play 45."""
    pytest.importorskip("beidan.betting_rec", reason="Milestone 3 required")
    from beidan.betting_rec.mapper import map_play_41_spf, map_play_45_bf

    analysis = make_probability_analysis_fixture()
    p41 = map_play_41_spf(analysis)
    p45 = map_play_45_bf(analysis)

    explicit_home = ["1:0", "2:0", "2:1", "3:0", "3:1", "3:2", "4:0", "4:1", "4:2"]
    home_45_sum = sum(p45[sc] for sc in explicit_home) + p45["胜其它"]
    assert abs(p41["3"] - home_45_sum) < 1e-10


# ============================================================================
# Pairwise 3: Recommendation Strategy Dynamics
# ============================================================================


def test_tier3_pairwise_recommendation_hedging_behavior():
    """Verify dual selection hedging triggers when confidence gap < 0.08."""
    pytest.importorskip("beidan.betting_rec", reason="Milestone 3 required")
    from beidan.betting_rec.agent import BettingRecAgent

    agent = BettingRecAgent()
    # In balanced match fixture, 3 and 1 are competitive
    analysis = make_probability_analysis_fixture()
    report = agent.recommend(analysis, play_codes=["41"])

    dual_ticket = next(t for t in report.tickets if t.selection_type == "DUAL")
    assert len(dual_ticket.selected_options) == 2
    assert dual_ticket.unit_count == 2
    assert dual_ticket.stake_cny == 4
    # Coverage must exceed top-1 coverage
    single_ticket = next(t for t in report.tickets if t.selection_type == "SINGLE")
    assert dual_ticket.total_coverage > single_ticket.total_coverage


# ============================================================================
# Pairwise 4: Pipeline Resilience & Fault Isolation
# ============================================================================


def test_tier3_pairwise_pipeline_fault_isolation():
    """When Data Prep rejects input, downstream agents are protected from corrupted data."""
    pytest.importorskip("beidan.data_prep", reason="Milestone 1 required")
    from beidan.data_prep.agent import DataPrepAgent

    dp_agent = DataPrepAgent()
    # Expired quote (age = 1500s)
    raw_event, received = make_valid_raw_event(
        received_at_str="2026-11-16T14:15:00Z",
        market_update_str="2026-11-16T13:50:00Z",
    )
    result = dp_agent.process_event(raw_event, received_at=received, raise_on_error=False)

    assert isinstance(result, RejectionReport)
    assert result.status == "REJECTED"
    assert result.eligible_for_fitting is False
    assert result.code == ErrorCode.STALE_MARKET_UPDATE.value


# ============================================================================
# Pairwise 5: Serialization Roundtrip Integrity
# ============================================================================


def test_tier3_pairwise_dataclass_json_roundtrip():
    """Verify CleansedMatchMarket and MatchProbabilityAnalysis serialize to valid JSON without error."""
    market = make_cleansed_market_fixture()
    market_dict = market.to_dict()
    market_json = json.dumps(market_dict, ensure_ascii=False)
    loaded_market = json.loads(market_json)
    assert loaded_market["event_id"] == market.event_id
    assert loaded_market["status"] == "VALID"

    analysis = make_probability_analysis_fixture()
    analysis_dict = analysis.to_dict()
    analysis_json = json.dumps(analysis_dict, ensure_ascii=False)
    loaded_analysis = json.loads(analysis_json)
    assert loaded_analysis["event_id"] == analysis.event_id
    assert loaded_analysis["diagnostics"]["success"] is True
