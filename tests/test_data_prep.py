"""R4 Independent Procedural Validation Suite for Data Prep Agent.

Tests 100% automated interception of corrupted, expired, or non-compliant market inputs
and 100% pairing integrity and structural correctness on real historical batches and edge cases.
"""

from __future__ import annotations

import copy
import json
import math
import sys
from dataclasses import FrozenInstanceError
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import pytest

# Ensure src layout is resolvable
_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from beidan.common.types import (
    CleansedMatchMarket,
    ErrorCode,
    MarketValidationError,
    QuoteLeg,
    RejectionReport,
)
from beidan.data_prep.agent import DataPrepAgent
from beidan.data_prep.validator import (
    devig_proportional,
    parse_utc_datetime,
    validate_decimal_odds,
    validate_freshness,
    validate_pre_kickoff,
    validate_quarter_line,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "historical_batches"


# ============================================================================
# Helpers to build synthetic valid base event payloads
# ============================================================================


def build_synthetic_valid_event() -> Dict[str, Any]:
    """Construct a minimal valid raw event matching all schema and timing invariants."""
    return {
        "id": "synthetic_match_001",
        "sport_key": "soccer_uefa_nations_league",
        "sport_title": "UEFA Nations League",
        "commence_time": "2026-11-16T18:00:00Z",
        "home_team": "TeamA",
        "away_team": "TeamB",
        "bookmakers": [
            {
                "key": "pinnacle",
                "title": "Pinnacle",
                "markets": [
                    {
                        "key": "h2h",
                        "last_update": "2026-11-16T14:00:00Z",
                        "outcomes": [
                            {"name": "TeamA", "price": 2.00},
                            {"name": "Draw", "price": 3.40},
                            {"name": "TeamB", "price": 3.80},
                        ],
                    },
                    {
                        "key": "spreads",
                        "last_update": "2026-11-16T14:00:00Z",
                        "outcomes": [
                            {"name": "TeamA", "price": 1.95, "point": -0.5},
                            {"name": "TeamB", "price": 1.95, "point": 0.5},
                        ],
                    },
                    {
                        "key": "alternate_spreads",
                        "last_update": "2026-11-16T14:00:00Z",
                        "outcomes": [
                            {"name": "TeamA", "price": 2.70, "point": -1.0},
                            {"name": "TeamB", "price": 1.48, "point": 1.0},
                        ],
                    },
                    {
                        "key": "totals",
                        "last_update": "2026-11-16T14:00:00Z",
                        "outcomes": [
                            {"name": "Over", "price": 1.90, "point": 2.5},
                            {"name": "Under", "price": 2.00, "point": 2.5},
                        ],
                    },
                    {
                        "key": "btts",
                        "last_update": "2026-11-16T14:00:00Z",
                        "outcomes": [
                            {"name": "Yes", "price": 1.85},
                            {"name": "No", "price": 2.05},
                        ],
                    },
                ],
            }
        ],
    }


# ============================================================================
# 1. Historical Batches Real-Data Tests
# ============================================================================


class TestHistoricalBatches:
    """Verifies DataPrepAgent against historical Nations League batches (2026-11-16 & 2026-11-17)."""

    def test_historical_batch_20261116_cleansing_and_interception(self) -> None:
        """Batch 2026-11-16 has 6 matches: 5 compliant admitted, 1 non-compliant intercepted (Finland)."""
        batch_dir = DATA_DIR / "2026-11-16"
        assert batch_dir.is_dir(), f"Missing directory: {batch_dir}"

        agent = DataPrepAgent()
        result = agent.process_batch(batch_dir)

        assert result["total_count"] == 6
        assert result["valid_count"] == 5
        assert result["rejected_count"] == 1
        assert abs(result["interception_rate"] - (1.0 / 6.0)) < 1e-6

        # Check the intercepted match
        rejections = result["rejected"]
        assert len(rejections) == 1
        rep = rejections[0]
        assert rep.event_id == "b37cfed1f792e0804c4f1e6a1c951f65"  # Finland vs San Marino
        assert rep.code == ErrorCode.MISSING_REQUIRED_MARKET.value
        assert "btts" in rep.message.lower()
        assert not rep.eligible_for_fitting

        # Check the 5 compliant matches
        valid_matches = result["valid"]
        assert len(valid_matches) == 5
        admitted_names = {(m.home_team, m.away_team) for m in valid_matches}
        expected_admitted = {
            ("Belarus", "Albania"),
            ("Belgium", "Italy"),
            ("France", "Turkey"),
            ("Croatia", "Czech Republic"),
            ("Spain", "England"),
        }
        assert admitted_names == expected_admitted

        for match in valid_matches:
            assert isinstance(match, CleansedMatchMarket)
            # EU: exactly 3 legs, proportional devig sum == 1.0
            assert len(match.h2h_quotes) == 3
            eu_probs = [q.implied_prob for q in match.h2h_quotes if q.implied_prob is not None]
            assert len(eu_probs) == 3
            assert abs(sum(eu_probs) - 1.0) < 1e-9

            # BTTS: exactly 2 legs, devig sum == 1.0
            assert len(match.btts_quotes) == 2
            btts_probs = [q.implied_prob for q in match.btts_quotes if q.implied_prob is not None]
            assert len(btts_probs) == 2
            assert abs(sum(btts_probs) - 1.0) < 1e-9

            # Spreads: even count (paired Home and Away legs)
            assert len(match.spread_quotes) > 0
            assert len(match.spread_quotes) % 2 == 0
            for i in range(0, len(match.spread_quotes), 2):
                h_leg = match.spread_quotes[i]
                a_leg = match.spread_quotes[i + 1]
                assert h_leg.outcome == match.home_team
                assert a_leg.outcome == match.away_team
                assert h_leg.point is not None and a_leg.point is not None
                # Home point == -Away point (or 0.0)
                assert abs(h_leg.point - (-a_leg.point)) < 1e-9
                # Line is quarter step
                assert abs(h_leg.point * 4.0 - round(h_leg.point * 4.0)) < 1e-9
                # Shallow tagging check
                expected_shallow = abs(h_leg.point) <= 0.5
                assert h_leg.is_shallow == expected_shallow
                assert a_leg.is_shallow == expected_shallow

            # Totals: even count (paired Over and Under legs)
            assert len(match.total_quotes) > 0
            assert len(match.total_quotes) % 2 == 0
            for i in range(0, len(match.total_quotes), 2):
                o_leg = match.total_quotes[i]
                u_leg = match.total_quotes[i + 1]
                assert o_leg.outcome == "Over"
                assert u_leg.outcome == "Under"
                assert o_leg.point is not None and u_leg.point is not None
                assert abs(o_leg.point - u_leg.point) < 1e-9
                assert o_leg.point > 0.0
                assert abs(o_leg.point * 4.0 - round(o_leg.point * 4.0)) < 1e-9

            # Freshness window
            assert -2.0 <= match.age_seconds <= 900.0
            # SHA-256 raw hash
            assert len(match.raw_hash) == 64

    def test_historical_batch_20261117_cleansing_and_interception(self) -> None:
        """Batch 2026-11-17 has 8 matches: 7 compliant admitted, 1 non-compliant intercepted (Lithuania)."""
        batch_dir = DATA_DIR / "2026-11-17"
        assert batch_dir.is_dir(), f"Missing directory: {batch_dir}"

        agent = DataPrepAgent()
        result = agent.process_batch(batch_dir)

        assert result["total_count"] == 8
        assert result["valid_count"] == 7
        assert result["rejected_count"] == 1
        assert abs(result["interception_rate"] - (1.0 / 8.0)) < 1e-6

        # Check intercepted match
        rep = result["rejected"][0]
        assert rep.event_id == "13eb6e805b513e9d1fbad120c68cd1a0"  # Lithuania vs Liechtenstein
        assert rep.code == ErrorCode.MISSING_REQUIRED_MARKET.value
        assert "btts" in rep.message.lower()

        # Check admitted matches
        valid_matches = result["valid"]
        assert len(valid_matches) == 7
        admitted_names = {(m.home_team, m.away_team) for m in valid_matches}
        expected_admitted = {
            ("Estonia", "Bulgaria"),
            ("Iceland", "Luxembourg"),
            ("Germany", "Netherlands"),
            ("Greece", "Serbia"),
            ("North Macedonia", "Slovenia"),
            ("Switzerland", "Scotland"),
            ("Gibraltar", "Malta"),
        }
        assert admitted_names == expected_admitted

        for match in valid_matches:
            assert len(match.h2h_quotes) == 3
            assert len(match.btts_quotes) == 2
            assert len(match.spread_quotes) >= 2
            assert len(match.total_quotes) >= 2
            assert -2.0 <= match.age_seconds <= 900.0


# ============================================================================
# 2. Timing and Freshness Window Tests (Rules DP-TIME-1 to DP-TIME-4)
# ============================================================================


class TestTimingAndFreshness:
    """Verifies freshness window [-2.0, 900.0] seconds and pre-kickoff invariants."""

    def test_freshness_window_boundaries_inclusive(self) -> None:
        """Boundary values -2.000s, 0.0s, and 900.000s are within valid window."""
        received = datetime(2026, 11, 16, 14, 0, 0, tzinfo=timezone.utc)

        # age = -2.000s
        upd_minus_2 = datetime(2026, 11, 16, 14, 0, 2, tzinfo=timezone.utc)
        age = validate_freshness(received, upd_minus_2)
        assert abs(age - (-2.0)) < 1e-9

        # age = 0.000s
        upd_exact = datetime(2026, 11, 16, 14, 0, 0, tzinfo=timezone.utc)
        age = validate_freshness(received, upd_exact)
        assert abs(age - 0.0) < 1e-9

        # age = 900.000s
        upd_900 = datetime(2026, 11, 16, 13, 45, 0, tzinfo=timezone.utc)
        age = validate_freshness(received, upd_900)
        assert abs(age - 900.0) < 1e-9

    def test_freshness_negative_drift_exceeded_interception(self) -> None:
        """Age < -2.0s triggers NEGATIVE_DRIFT_EXCEEDED."""
        received = datetime(2026, 11, 16, 14, 0, 0, tzinfo=timezone.utc)
        # 2.001 seconds into the future
        upd_too_future = datetime(2026, 11, 16, 14, 0, 2, 1000, tzinfo=timezone.utc)

        with pytest.raises(MarketValidationError) as exc_info:
            validate_freshness(received, upd_too_future)
        assert exc_info.value.code == ErrorCode.NEGATIVE_DRIFT_EXCEEDED.value

        # Test through agent
        event = build_synthetic_valid_event()
        event["bookmakers"][0]["markets"][0]["last_update"] = "2026-11-16T14:00:03Z"
        agent = DataPrepAgent()
        rep = agent.process_event(event, received_at="2026-11-16T14:00:00Z")
        assert isinstance(rep, RejectionReport)
        assert rep.code == ErrorCode.NEGATIVE_DRIFT_EXCEEDED.value

    def test_freshness_stale_market_update_interception(self) -> None:
        """Age > 900.0s triggers STALE_MARKET_UPDATE."""
        received = datetime(2026, 11, 16, 14, 0, 0, tzinfo=timezone.utc)
        # 900.001 seconds in the past (15 minutes + 1ms)
        upd_stale = datetime(2026, 11, 16, 13, 44, 59, 999000, tzinfo=timezone.utc)

        with pytest.raises(MarketValidationError) as exc_info:
            validate_freshness(received, upd_stale)
        assert exc_info.value.code == ErrorCode.STALE_MARKET_UPDATE.value

        # Test through agent
        event = build_synthetic_valid_event()
        event["bookmakers"][0]["markets"][0]["last_update"] = "2026-11-16T13:44:00Z"
        agent = DataPrepAgent()
        rep = agent.process_event(event, received_at="2026-11-16T14:00:00Z")
        assert isinstance(rep, RejectionReport)
        assert rep.code == ErrorCode.STALE_MARKET_UPDATE.value

    def test_post_kickoff_market_update_interception(self) -> None:
        """Market update updated at or after kickoff triggers POST_KICKOFF_MARKET."""
        kickoff = datetime(2026, 11, 16, 18, 0, 0, tzinfo=timezone.utc)
        received = datetime(2026, 11, 16, 17, 59, 0, tzinfo=timezone.utc)

        # Equal to kickoff
        with pytest.raises(MarketValidationError) as exc_info:
            validate_pre_kickoff(received, kickoff, kickoff)
        assert exc_info.value.code == ErrorCode.POST_KICKOFF_MARKET.value

        # After kickoff
        upd_after = datetime(2026, 11, 16, 18, 5, 0, tzinfo=timezone.utc)
        with pytest.raises(MarketValidationError) as exc_info:
            validate_pre_kickoff(received, upd_after, kickoff)
        assert exc_info.value.code == ErrorCode.POST_KICKOFF_MARKET.value

    def test_post_kickoff_receipt_interception(self) -> None:
        """Receipt timestamp at or after kickoff triggers POST_KICKOFF_RECEIPT."""
        kickoff = datetime(2026, 11, 16, 18, 0, 0, tzinfo=timezone.utc)
        market_upd = datetime(2026, 11, 16, 17, 50, 0, tzinfo=timezone.utc)

        with pytest.raises(MarketValidationError) as exc_info:
            validate_pre_kickoff(kickoff, market_upd, kickoff)
        assert exc_info.value.code == ErrorCode.POST_KICKOFF_RECEIPT.value

        # Through agent
        event = build_synthetic_valid_event()
        agent = DataPrepAgent()
        rep = agent.process_event(event, received_at="2026-11-16T18:00:00Z")
        assert isinstance(rep, RejectionReport)
        assert rep.code == ErrorCode.POST_KICKOFF_RECEIPT.value

    def test_invalid_timestamps(self) -> None:
        """Non-ISO or naive timestamps raise INVALID_TIMESTAMP."""
        with pytest.raises(MarketValidationError) as exc1:
            parse_utc_datetime("not-a-timestamp")
        assert exc1.value.code == ErrorCode.INVALID_TIMESTAMP.value

        with pytest.raises(MarketValidationError) as exc2:
            # Naive datetime
            parse_utc_datetime(datetime(2026, 11, 16, 12, 0, 0))
        assert exc2.value.code == ErrorCode.INVALID_TIMESTAMP.value

        with pytest.raises(MarketValidationError) as exc3:
            parse_utc_datetime(None)
        assert exc3.value.code == ErrorCode.INVALID_TIMESTAMP.value


# ============================================================================
# 3. Target Bookmaker Validation Tests (Rule DP-BOOK-1)
# ============================================================================


class TestTargetBookmaker:
    """Verifies Pinnacle bookmaker isolation and uniqueness."""

    def test_missing_pinnacle_bookmaker(self) -> None:
        """Payload without Pinnacle raises TARGET_BOOKMAKER_MISSING."""
        event = build_synthetic_valid_event()
        event["bookmakers"] = [{"key": "draftkings", "title": "DraftKings", "markets": []}]
        agent = DataPrepAgent()
        rep = agent.process_event(event, received_at="2026-11-16T14:00:05Z")
        assert isinstance(rep, RejectionReport)
        assert rep.code == ErrorCode.TARGET_BOOKMAKER_MISSING.value

    def test_duplicate_pinnacle_bookmaker(self) -> None:
        """Duplicate Pinnacle bookmakers trigger DUPLICATE_BOOKMAKER."""
        event = build_synthetic_valid_event()
        event["bookmakers"].append(copy.deepcopy(event["bookmakers"][0]))
        agent = DataPrepAgent()
        rep = agent.process_event(event, received_at="2026-11-16T14:00:05Z")
        assert isinstance(rep, RejectionReport)
        assert rep.code == ErrorCode.DUPLICATE_BOOKMAKER.value


# ============================================================================
# 4. Required Market Completeness Tests (Rule DP-COMPL-1)
# ============================================================================


class TestRequiredMarketCompleteness:
    """Verifies that all 4 core families (EU, AH, OU, BTTS) are strictly required."""

    def test_missing_h2h_market(self) -> None:
        event = build_synthetic_valid_event()
        event["bookmakers"][0]["markets"] = [
            m for m in event["bookmakers"][0]["markets"] if m["key"] != "h2h"
        ]
        agent = DataPrepAgent()
        rep = agent.process_event(event, received_at="2026-11-16T14:00:05Z")
        assert rep.code == ErrorCode.MISSING_REQUIRED_MARKET.value
        assert "h2h" in rep.message.lower()

    def test_missing_btts_market(self) -> None:
        event = build_synthetic_valid_event()
        event["bookmakers"][0]["markets"] = [
            m for m in event["bookmakers"][0]["markets"] if m["key"] != "btts"
        ]
        agent = DataPrepAgent()
        rep = agent.process_event(event, received_at="2026-11-16T14:00:05Z")
        assert rep.code == ErrorCode.MISSING_REQUIRED_MARKET.value
        assert "btts" in rep.message.lower()

    def test_missing_ah_family(self) -> None:
        event = build_synthetic_valid_event()
        event["bookmakers"][0]["markets"] = [
            m for m in event["bookmakers"][0]["markets"]
            if m["key"] not in ("spreads", "alternate_spreads")
        ]
        agent = DataPrepAgent()
        rep = agent.process_event(event, received_at="2026-11-16T14:00:05Z")
        assert rep.code == ErrorCode.MISSING_REQUIRED_MARKET.value
        assert "spreads" in rep.message.lower()

    def test_missing_ou_family(self) -> None:
        event = build_synthetic_valid_event()
        event["bookmakers"][0]["markets"] = [
            m for m in event["bookmakers"][0]["markets"]
            if m["key"] not in ("totals", "alternate_totals")
        ]
        agent = DataPrepAgent()
        rep = agent.process_event(event, received_at="2026-11-16T14:00:05Z")
        assert rep.code == ErrorCode.MISSING_REQUIRED_MARKET.value
        assert "totals" in rep.message.lower()


# ============================================================================
# 5. Decimal Odds Validation Tests (Rule DP-ODDS-1, DP-ODDS-2)
# ============================================================================


class TestDecimalOdds:
    """Verifies decimal odds must be numerical, finite, not boolean, and > 1.0."""

    @pytest.mark.parametrize(
        "invalid_price",
        [1.000, 0.999, 0.50, 0.0, -1.5, float("nan"), float("inf"), float("-inf"), True, False, "2.10"],
    )
    def test_invalid_decimal_odds_values(self, invalid_price: Any) -> None:
        with pytest.raises(MarketValidationError) as exc_info:
            validate_decimal_odds(invalid_price)
        assert exc_info.value.code == ErrorCode.INVALID_DECIMAL_ODDS.value

    def test_valid_decimal_odds(self) -> None:
        assert validate_decimal_odds(1.001) == 1.001
        assert validate_decimal_odds(2.50) == 2.50
        assert validate_decimal_odds(100.0) == 100.0

    def test_agent_intercepts_invalid_odds(self) -> None:
        event = build_synthetic_valid_event()
        event["bookmakers"][0]["markets"][0]["outcomes"][0]["price"] = 1.000
        agent = DataPrepAgent()
        rep = agent.process_event(event, received_at="2026-11-16T14:00:05Z")
        assert isinstance(rep, RejectionReport)
        assert rep.code == ErrorCode.INVALID_DECIMAL_ODDS.value


# ============================================================================
# 6. Quarter-Goal Step Line Validation Tests (Rule DP-LINE-1)
# ============================================================================


class TestQuarterStepLine:
    """Verifies that handicap and total lines are exact quarter-steps (multiples of 0.25)."""

    @pytest.mark.parametrize("valid_line", [0.0, -0.25, 0.25, -0.5, 0.5, -0.75, 0.75, 1.0, 2.25, -3.75])
    def test_valid_quarter_step_lines(self, valid_line: float) -> None:
        assert abs(validate_quarter_line(valid_line) - valid_line) < 1e-9

    @pytest.mark.parametrize("invalid_line", [0.30, 0.33, 2.15, -0.10, 0.85, 1.11, float("nan"), float("inf"), True])
    def test_invalid_quarter_step_lines(self, invalid_line: Any) -> None:
        with pytest.raises(MarketValidationError) as exc_info:
            validate_quarter_line(invalid_line)
        assert exc_info.value.code == ErrorCode.NON_QUARTER_GOAL_LINE.value

    def test_agent_intercepts_non_quarter_line(self) -> None:
        event = build_synthetic_valid_event()
        event["bookmakers"][0]["markets"][1]["outcomes"][0]["point"] = -0.30
        agent = DataPrepAgent()
        rep = agent.process_event(event, received_at="2026-11-16T14:00:05Z")
        assert isinstance(rep, RejectionReport)
        assert rep.code == ErrorCode.NON_QUARTER_GOAL_LINE.value


# ============================================================================
# 7. Two-Leg Pairing Tests (Rule DP-LINE-2 to DP-LINE-5)
# ============================================================================


class TestTwoLegPairing:
    """Verifies pairing of Home/Away for AH, Over/Under for OU, and exact outcomes for EU/BTTS."""

    def test_ah_unpaired_line_interception(self) -> None:
        """AH with Home line without corresponding Away line triggers UNPAIRED_AH_LINE."""
        event = build_synthetic_valid_event()
        # Change Away point so lines do not cancel out
        event["bookmakers"][0]["markets"][1]["outcomes"][1]["point"] = 0.75
        agent = DataPrepAgent()
        rep = agent.process_event(event, received_at="2026-11-16T14:00:05Z")
        assert isinstance(rep, RejectionReport)
        assert rep.code == ErrorCode.UNPAIRED_AH_LINE.value

    def test_ou_unpaired_line_interception(self) -> None:
        """OU with Over line without matching Under line triggers UNPAIRED_OU_LINE."""
        event = build_synthetic_valid_event()
        # Change Under point
        event["bookmakers"][0]["markets"][3]["outcomes"][1]["point"] = 3.5
        agent = DataPrepAgent()
        rep = agent.process_event(event, received_at="2026-11-16T14:00:05Z")
        assert isinstance(rep, RejectionReport)
        assert rep.code == ErrorCode.UNPAIRED_OU_LINE.value

    def test_eu_outcomes_missing_or_corrupted(self) -> None:
        """EU with missing Draw or wrong count triggers INVALID_EU_OUTCOMES."""
        event = build_synthetic_valid_event()
        # Remove Draw
        event["bookmakers"][0]["markets"][0]["outcomes"] = [
            {"name": "TeamA", "price": 2.0},
            {"name": "TeamB", "price": 3.0},
        ]
        agent = DataPrepAgent()
        rep = agent.process_event(event, received_at="2026-11-16T14:00:05Z")
        assert rep.code == ErrorCode.INVALID_EU_OUTCOMES.value

    def test_btts_outcomes_missing_or_corrupted(self) -> None:
        """BTTS with invalid outcome names triggers INVALID_BTTS_OUTCOMES."""
        event = build_synthetic_valid_event()
        event["bookmakers"][0]["markets"][4]["outcomes"] = [
            {"name": "Yes", "price": 1.9},
            {"name": "Maybe", "price": 1.9},
        ]
        agent = DataPrepAgent()
        rep = agent.process_event(event, received_at="2026-11-16T14:00:05Z")
        assert rep.code == ErrorCode.INVALID_BTTS_OUTCOMES.value


# ============================================================================
# 8. Deduplication and Precedence Tests (Rule DP-DEDUP-1)
# ============================================================================


class TestDeduplication:
    """Verifies that line duplicates between main and alternate markets are properly resolved."""

    def test_deduplication_newer_timestamp_precedence(self) -> None:
        """When duplicate line exists, the quote with strictly newer timestamp wins."""
        event = build_synthetic_valid_event()
        # Main spreads line -0.5 has older timestamp 14:00:00Z with price 1.95
        # Add alternate_spreads with line -0.5 at 14:05:00Z with price 2.10
        event["bookmakers"][0]["markets"][2]["outcomes"].extend([
            {"name": "TeamA", "price": 2.10, "point": -0.5},
            {"name": "TeamB", "price": 1.80, "point": 0.5},
        ])
        event["bookmakers"][0]["markets"][2]["last_update"] = "2026-11-16T14:05:00Z"

        agent = DataPrepAgent()
        cleansed = agent.cleanse_event(event, received_at="2026-11-16T14:06:00Z")
        # Line -0.5 should have price 2.10 (from alternate_spreads)
        leg_minus_half = next(
            q for q in cleansed.spread_quotes
            if q.outcome == "TeamA" and q.point == -0.5
        )
        assert leg_minus_half.price == 2.10
        assert leg_minus_half.source_market == "alternate_spreads"

    def test_deduplication_timestamp_tie_main_market_precedence(self) -> None:
        """When duplicate line has identical timestamp, main market 'spreads' wins."""
        event = build_synthetic_valid_event()
        # Both markets updated at 14:00:00Z
        event["bookmakers"][0]["markets"][2]["outcomes"].extend([
            {"name": "TeamA", "price": 2.10, "point": -0.5},
            {"name": "TeamB", "price": 1.80, "point": 0.5},
        ])
        event["bookmakers"][0]["markets"][2]["last_update"] = "2026-11-16T14:00:00Z"

        agent = DataPrepAgent()
        cleansed = agent.cleanse_event(event, received_at="2026-11-16T14:05:00Z")
        leg_minus_half = next(
            q for q in cleansed.spread_quotes
            if q.outcome == "TeamA" and q.point == -0.5
        )
        assert leg_minus_half.price == 1.95
        assert leg_minus_half.source_market == "spreads"


# ============================================================================
# 9. Shallow AH Line Tagging Tests (Rule DP-SHALLOW-1)
# ============================================================================


class TestShallowAHTagging:
    """Verifies that Asian Handicap lines with |L| <= 0.5 are tagged as shallow."""

    def test_shallow_and_deep_lines(self) -> None:
        event = build_synthetic_valid_event()
        # Add multiple lines: 0.0, -0.25, -0.5, -0.75, -1.0
        event["bookmakers"][0]["markets"][2]["outcomes"] = [
            {"name": "TeamA", "price": 1.90, "point": 0.0},
            {"name": "TeamB", "price": 1.90, "point": 0.0},
            {"name": "TeamA", "price": 1.92, "point": -0.25},
            {"name": "TeamB", "price": 1.92, "point": 0.25},
            {"name": "TeamA", "price": 1.95, "point": -0.5},
            {"name": "TeamB", "price": 1.95, "point": 0.5},
            {"name": "TeamA", "price": 2.20, "point": -0.75},
            {"name": "TeamB", "price": 1.70, "point": 0.75},
            {"name": "TeamA", "price": 2.70, "point": -1.0},
            {"name": "TeamB", "price": 1.48, "point": 1.0},
        ]
        agent = DataPrepAgent()
        cleansed = agent.cleanse_event(event, received_at="2026-11-16T14:05:00Z")

        for q in cleansed.spread_quotes:
            if q.outcome == "TeamA":
                assert q.point is not None
                if abs(q.point) <= 0.5:
                    assert q.is_shallow is True, f"Line {q.point} should be tagged shallow"
                else:
                    assert q.is_shallow is False, f"Line {q.point} should not be tagged shallow"


# ============================================================================
# 10. Immutability, Serialization and De-juicing Accuracy
# ============================================================================


class TestImmutabilityAndDevig:
    """Verifies frozen dataclass immutability, JSON roundtrip, and proportional de-juicing math."""

    def test_cleansed_match_immutability(self) -> None:
        event = build_synthetic_valid_event()
        agent = DataPrepAgent()
        cleansed = agent.cleanse_event(event, received_at="2026-11-16T14:05:00Z")

        with pytest.raises(FrozenInstanceError):
            cleansed.event_id = "new_id"  # type: ignore

        with pytest.raises(FrozenInstanceError):
            cleansed.age_seconds = 100.0  # type: ignore

    def test_serialization_roundtrip(self) -> None:
        event = build_synthetic_valid_event()
        agent = DataPrepAgent()
        cleansed = agent.cleanse_event(event, received_at="2026-11-16T14:05:00Z")

        as_dict = cleansed.to_dict()
        assert as_dict["status"] == "VALID"
        assert as_dict["eligible_for_fitting"] is True
        assert len(as_dict["h2h_quotes"]) == 3
        # JSON dump must succeed without TypeError
        dumped = json.dumps(as_dict)
        assert len(dumped) > 100

    def test_proportional_devig_exact_normalization(self) -> None:
        odds = [2.00, 3.40, 3.80]
        probs = devig_proportional(odds)
        assert len(probs) == 3
        assert abs(sum(probs) - 1.0) < 1e-12
        # Check individual formula: (1/o_i) / sum(1/o)
        inv = [1.0 / o for o in odds]
        tot = sum(inv)
        for p, i in zip(probs, inv):
            assert abs(p - (i / tot)) < 1e-12


# ============================================================================
# 11. Additional Structural and Adversarial Edge Cases
# ============================================================================


class TestAdversarialAndEdgeCases:
    """Tests robustness against severely corrupted or adversarial inputs."""

    def test_event_missing_team_names(self) -> None:
        event = build_synthetic_valid_event()
        event["home_team"] = ""
        agent = DataPrepAgent()
        rep = agent.process_event(event, received_at="2026-11-16T14:05:00Z")
        assert rep.code == ErrorCode.INVALID_INPUT.value

    def test_event_missing_kickoff(self) -> None:
        event = build_synthetic_valid_event()
        del event["commence_time"]
        agent = DataPrepAgent()
        rep = agent.process_event(event, received_at="2026-11-16T14:05:00Z")
        assert rep.code == ErrorCode.INVALID_TIMESTAMP.value

    def test_event_not_dict(self) -> None:
        agent = DataPrepAgent()
        rep = agent.process_event(["not", "a", "dict"], received_at="2026-11-16T14:05:00Z")  # type: ignore
        assert rep.code == ErrorCode.INVALID_INPUT.value

    def test_bookmakers_not_list(self) -> None:
        event = build_synthetic_valid_event()
        event["bookmakers"] = "invalid_bookmakers"
        agent = DataPrepAgent()
        rep = agent.process_event(event, received_at="2026-11-16T14:05:00Z")
        assert rep.code == ErrorCode.TARGET_BOOKMAKER_MISSING.value

    def test_markets_not_list(self) -> None:
        event = build_synthetic_valid_event()
        event["bookmakers"][0]["markets"] = "invalid_markets"
        agent = DataPrepAgent()
        rep = agent.process_event(event, received_at="2026-11-16T14:05:00Z")
        assert rep.code == ErrorCode.MISSING_REQUIRED_MARKET.value

    def test_duplicate_h2h_markets(self) -> None:
        event = build_synthetic_valid_event()
        event["bookmakers"][0]["markets"].append(
            copy.deepcopy(event["bookmakers"][0]["markets"][0])
        )
        agent = DataPrepAgent()
        rep = agent.process_event(event, received_at="2026-11-16T14:05:00Z")
        assert rep.code == ErrorCode.INVALID_INPUT.value

    def test_duplicate_btts_markets(self) -> None:
        event = build_synthetic_valid_event()
        event["bookmakers"][0]["markets"].append(
            copy.deepcopy(event["bookmakers"][0]["markets"][4])
        )
        agent = DataPrepAgent()
        rep = agent.process_event(event, received_at="2026-11-16T14:05:00Z")
        assert rep.code == ErrorCode.INVALID_INPUT.value

    def test_ah_duplicate_point_same_side(self) -> None:
        event = build_synthetic_valid_event()
        # Duplicate Home leg at point -0.5
        event["bookmakers"][0]["markets"][1]["outcomes"].append(
            {"name": "TeamA", "price": 2.05, "point": -0.5}
        )
        agent = DataPrepAgent()
        rep = agent.process_event(event, received_at="2026-11-16T14:05:00Z")
        assert rep.code == ErrorCode.INVALID_INPUT.value

    def test_ou_duplicate_point_same_side(self) -> None:
        event = build_synthetic_valid_event()
        # Duplicate Over leg at point 2.5
        event["bookmakers"][0]["markets"][3]["outcomes"].append(
            {"name": "Over", "price": 1.95, "point": 2.5}
        )
        agent = DataPrepAgent()
        rep = agent.process_event(event, received_at="2026-11-16T14:05:00Z")
        assert rep.code == ErrorCode.INVALID_INPUT.value

    def test_totals_point_negative_or_zero(self) -> None:
        event = build_synthetic_valid_event()
        event["bookmakers"][0]["markets"][3]["outcomes"] = [
            {"name": "Over", "price": 1.95, "point": 0.0},
            {"name": "Under", "price": 1.95, "point": 0.0},
        ]
        agent = DataPrepAgent()
        rep = agent.process_event(event, received_at="2026-11-16T14:05:00Z")
        assert rep.code == ErrorCode.NON_QUARTER_GOAL_LINE.value

    def test_cleanse_event_raises_on_error(self) -> None:
        event = build_synthetic_valid_event()
        event["bookmakers"][0]["markets"] = []  # will fail validation
        agent = DataPrepAgent()
        with pytest.raises(MarketValidationError) as exc_info:
            agent.cleanse_event(event, received_at="2026-11-16T14:05:00Z")
        assert exc_info.value.code == ErrorCode.MISSING_REQUIRED_MARKET.value

    def test_process_file_with_companion_meta(self) -> None:
        qf = DATA_DIR / "2026-11-16" / "raw" / "quotes_01.json"
        agent = DataPrepAgent()
        cleansed = agent.process_file(qf)
        assert isinstance(cleansed, CleansedMatchMarket)
        assert cleansed.event_id == "083c61d3c0c86e7d75ee8ac8f6f66461"
        assert cleansed.home_team == "Belarus"
        assert cleansed.away_team == "Albania"

    def test_rejection_report_serialization(self) -> None:
        rep = RejectionReport(
            event_id="test_ev",
            code=ErrorCode.STALE_MARKET_UPDATE.value,
            message="Quote is stale",
            details={"age": 950.0},
        )
        d = rep.to_dict()
        assert d["event_id"] == "test_ev"
        assert d["code"] == "STALE_MARKET_UPDATE"
        assert d["eligible_for_fitting"] is False
        dumped = json.dumps(d)
        assert "STALE_MARKET_UPDATE" in dumped
