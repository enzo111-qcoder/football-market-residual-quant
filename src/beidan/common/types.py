"""Common data types, domain models, error codes, and exceptions.

Strictly aligned with PROJECT.md § Interface Contracts and spec_rules.md.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union


class ErrorCode(str, Enum):
    """Standardized diagnostic error codes for Data Prep and downstream validation."""

    NEGATIVE_DRIFT_EXCEEDED = "NEGATIVE_DRIFT_EXCEEDED"
    STALE_MARKET_UPDATE = "STALE_MARKET_UPDATE"
    POST_KICKOFF_MARKET = "POST_KICKOFF_MARKET"
    POST_KICKOFF_RECEIPT = "POST_KICKOFF_RECEIPT"
    TARGET_BOOKMAKER_MISSING = "TARGET_BOOKMAKER_MISSING"
    DUPLICATE_BOOKMAKER = "DUPLICATE_BOOKMAKER"
    MISSING_REQUIRED_MARKET = "MISSING_REQUIRED_MARKET"
    INVALID_DECIMAL_ODDS = "INVALID_DECIMAL_ODDS"
    NON_QUARTER_GOAL_LINE = "NON_QUARTER_GOAL_LINE"
    UNPAIRED_AH_LINE = "UNPAIRED_AH_LINE"
    UNPAIRED_OU_LINE = "UNPAIRED_OU_LINE"
    INVALID_EU_OUTCOMES = "INVALID_EU_OUTCOMES"
    INVALID_BTTS_OUTCOMES = "INVALID_BTTS_OUTCOMES"
    INVALID_TIMESTAMP = "INVALID_TIMESTAMP"
    INVALID_INPUT = "INVALID_INPUT"


class MarketValidationError(Exception):
    """Exception raised when raw market data fails admission invariants."""

    def __init__(
        self,
        code: Union[ErrorCode, str],
        message: str,
        details: Optional[Dict[str, Any]] = None,
        event_id: str = "",
    ) -> None:
        raw_code = code.value if isinstance(code, ErrorCode) else str(code)
        super().__init__(f"[{raw_code}] {message}")
        self.code = raw_code
        self.message = message
        self.details = details or {}
        self.event_id = event_id

    def to_report(self, event_id: Optional[str] = None) -> "RejectionReport":
        """Convert this error into a structured RejectionReport."""
        return RejectionReport(
            event_id=event_id or self.event_id,
            code=self.code,
            message=self.message,
            details=self.details,
            status="REJECTED",
            eligible_for_fitting=False,
        )


@dataclass(frozen=True)
class RejectionReport:
    """Diagnostic report emitted when an event fails validation."""

    event_id: str
    code: str
    message: str
    details: Dict[str, Any] = field(default_factory=dict)
    status: str = "REJECTED"
    eligible_for_fitting: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """Convert report to JSON-serializable dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class QuoteLeg:
    """Individual outcome leg within a market quote."""

    outcome: str
    price: float
    point: Optional[float] = None
    market_key: str = ""
    source_market: str = ""
    last_update: Optional[datetime] = None
    age_seconds: Optional[float] = None
    implied_prob: Optional[float] = None
    is_shallow: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """Convert leg to JSON-serializable dictionary."""
        d = asdict(self)
        if self.last_update is not None:
            d["last_update"] = self.last_update.isoformat()
        return d


@dataclass(frozen=True)
class CleansedMatchMarket:
    """Standardized cleansed match market data contract.

    Immutable container produced by Data Prep Agent and ingested by Match Analysis Agent.
    """

    event_id: str
    home_team: str
    away_team: str
    kickoff_time: datetime
    received_at: datetime
    market_updated_at: datetime
    age_seconds: float
    h2h_quotes: Tuple[QuoteLeg, ...]       # 3 legs: Home, Draw, Away
    spread_quotes: Tuple[QuoteLeg, ...]    # Paired AH legs with line step 0.25
    total_quotes: Tuple[QuoteLeg, ...]     # Paired OU legs with line step 0.25
    btts_quotes: Tuple[QuoteLeg, ...]      # 2 legs: Yes, No
    raw_hash: str
    home_zh: str = ""
    away_zh: str = ""
    sport_key: str = "soccer_uefa_nations_league"
    bookmaker: str = "pinnacle"

    def to_dict(self) -> Dict[str, Any]:
        """Convert cleansed match data to JSON-serializable dictionary."""
        return {
            "event_id": self.event_id,
            "home_team": self.home_team,
            "away_team": self.away_team,
            "home_zh": self.home_zh,
            "away_zh": self.away_zh,
            "sport_key": self.sport_key,
            "kickoff_time": self.kickoff_time.isoformat(),
            "received_at": self.received_at.isoformat(),
            "market_updated_at": self.market_updated_at.isoformat(),
            "age_seconds": self.age_seconds,
            "bookmaker": self.bookmaker,
            "raw_hash": self.raw_hash,
            "h2h_quotes": [q.to_dict() for q in self.h2h_quotes],
            "spread_quotes": [q.to_dict() for q in self.spread_quotes],
            "total_quotes": [q.to_dict() for q in self.total_quotes],
            "btts_quotes": [q.to_dict() for q in self.btts_quotes],
            "status": "VALID",
            "eligible_for_fitting": True,
        }


# ============================================================================
# Downstream Interface Contracts (Match Analysis & Betting Recommendation)
# ============================================================================


@dataclass(frozen=True)
class ModelParameters:
    """Fitted 4-parameter score model configuration."""

    mu: float
    s: float
    phi: float
    delta: float

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class SolverDiagnostics:
    """Optimization solver convergence and validation diagnostics."""

    success: bool
    weighted_dist: float
    tail_mass: float
    norm_error: float
    max_euro_dev_pp: float
    all_start_objectives: Tuple[float, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ExpectedGoals:
    """Expected goal statistics derived from joint distribution."""

    home: float
    away: float
    total: float
    diff: float

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class MatchProbabilityAnalysis:
    """Objective probability analysis output from Match Analysis Agent."""

    event_id: str
    match_name: str
    kickoff_time: datetime
    model_params: ModelParameters
    diagnostics: SolverDiagnostics
    expected_goals: ExpectedGoals
    score_matrix_11x11: List[List[float]]
    derived_1x2: Dict[str, float]
    derived_total_goals: Dict[int, float]
    derived_btts: Dict[str, float]
    full_joint_distribution: Dict[Tuple[int, int], float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_id": self.event_id,
            "match_name": self.match_name,
            "kickoff_time": self.kickoff_time.isoformat(),
            "model_params": self.model_params.to_dict(),
            "diagnostics": self.diagnostics.to_dict(),
            "expected_goals": self.expected_goals.to_dict(),
            "score_matrix_11x11": self.score_matrix_11x11,
            "derived_1x2": self.derived_1x2,
            "derived_total_goals": {str(k): v for k, v in self.derived_total_goals.items()},
            "derived_btts": self.derived_btts,
        }


@dataclass(frozen=True)
class TerminalTicket:
    """Physical China Sports Lottery BeiDan single terminal ticket."""

    event_id: str
    match_name: str
    play_code: str                         # "41", "42", "43", "45"
    play_name: str                         # "胜平负", "上下盘单双", "总进球数", "单场比分"
    selection_type: str                    # "SINGLE" (Top-1) or "DUAL" (Top-2)
    selected_options: List[str]            # e.g. ["3"] or ["上单", "上双"]
    model_probabilities: Dict[str, float]
    total_coverage: float
    ticket_notation: str                   # e.g. "[41] 德国—荷兰: 胜(3)"
    unit_count: int = 1
    stake_cny: int = 2

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BeiDanRecommendationReport:
    """Recommendation bundle for a single match across BeiDan terminal plays."""

    event_id: str
    match_name: str
    kickoff_time: datetime
    tickets: Tuple[TerminalTicket, ...]
    audit: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_id": self.event_id,
            "match_name": self.match_name,
            "kickoff_time": self.kickoff_time.isoformat(),
            "tickets": [t.to_dict() for t in self.tickets],
            "audit": self.audit,
        }
