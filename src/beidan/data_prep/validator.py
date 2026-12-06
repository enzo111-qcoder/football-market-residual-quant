"""Validation primitives and rule invariants for Data Prep Agent.

Enforces pre-kickoff constraints, freshness windows, target bookmaker rules,
decimal odds boundaries, quarter-step line validation, and two-leg market pairing.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

from beidan.common.types import ErrorCode, MarketValidationError


def parse_utc_datetime(value: Any, field_name: str = "timestamp") -> datetime:
    """Parse ISO-8601 string or datetime into UTC datetime object."""
    if isinstance(value, datetime):
        if value.tzinfo is None:
            raise MarketValidationError(
                ErrorCode.INVALID_TIMESTAMP,
                f"{field_name}: datetime object must be timezone-aware (got naive datetime)",
                details={"value": str(value)},
            )
        return value.astimezone(timezone.utc)

    if not isinstance(value, str) or not value.strip():
        raise MarketValidationError(
            ErrorCode.INVALID_TIMESTAMP,
            f"{field_name}: timestamp must be a non-empty string or datetime (got {type(value).__name__})",
            details={"value": repr(value)},
        )

    try:
        iso_str = value.strip().replace("Z", "+00:00")
        dt = datetime.fromisoformat(iso_str)
        if dt.tzinfo is None:
            raise ValueError("Missing timezone information")
        return dt.astimezone(timezone.utc)
    except Exception as exc:
        raise MarketValidationError(
            ErrorCode.INVALID_TIMESTAMP,
            f"{field_name}: failed to parse ISO-8601 timestamp '{value}': {exc}",
            details={"value": value},
        ) from exc


def validate_pre_kickoff(
    received_at: datetime,
    market_updated_at: datetime,
    kickoff_time: datetime,
    event_id: str = "",
) -> None:
    """Enforce pre-kickoff receipt and market update invariants."""
    if received_at >= kickoff_time:
        raise MarketValidationError(
            ErrorCode.POST_KICKOFF_RECEIPT,
            f"Ingestion payload received at or after kickoff ({received_at.isoformat()} >= {kickoff_time.isoformat()})",
            details={
                "received_at": received_at.isoformat(),
                "kickoff_time": kickoff_time.isoformat(),
            },
            event_id=event_id,
        )

    if market_updated_at >= kickoff_time:
        raise MarketValidationError(
            ErrorCode.POST_KICKOFF_MARKET,
            f"Market quote updated at or after kickoff ({market_updated_at.isoformat()} >= {kickoff_time.isoformat()})",
            details={
                "market_updated_at": market_updated_at.isoformat(),
                "kickoff_time": kickoff_time.isoformat(),
            },
            event_id=event_id,
        )


def validate_freshness(
    received_at: datetime,
    market_updated_at: datetime,
    min_age_seconds: float = -2.0,
    max_age_seconds: float = 900.0,
    event_id: str = "",
    market_key: str = "",
) -> float:
    """Enforce quote freshness window [-2.0, 900.0] seconds."""
    age_seconds = (received_at - market_updated_at).total_seconds()

    if age_seconds < min_age_seconds:
        raise MarketValidationError(
            ErrorCode.NEGATIVE_DRIFT_EXCEEDED,
            f"Market quote negative drift exceeded: age={age_seconds:.3f}s < {min_age_seconds}s "
            f"(market={market_key}, updated={market_updated_at.isoformat()}, received={received_at.isoformat()})",
            details={
                "age_seconds": age_seconds,
                "limit": min_age_seconds,
                "market_key": market_key,
            },
            event_id=event_id,
        )

    if age_seconds > max_age_seconds:
        raise MarketValidationError(
            ErrorCode.STALE_MARKET_UPDATE,
            f"Market quote stale: age={age_seconds:.3f}s > {max_age_seconds}s "
            f"(market={market_key}, updated={market_updated_at.isoformat()}, received={received_at.isoformat()})",
            details={
                "age_seconds": age_seconds,
                "limit": max_age_seconds,
                "market_key": market_key,
            },
            event_id=event_id,
        )

    return age_seconds


def validate_target_bookmaker(
    bookmakers: Any,
    target_key: str = "pinnacle",
    event_id: str = "",
) -> Dict[str, Any]:
    """Verify presence and uniqueness of target bookmaker (Pinnacle)."""
    if not isinstance(bookmakers, list):
        raise MarketValidationError(
            ErrorCode.TARGET_BOOKMAKER_MISSING,
            f"Expected 'bookmakers' to be a list, got {type(bookmakers).__name__}",
            event_id=event_id,
        )

    matched = [
        b for b in bookmakers
        if isinstance(b, dict) and b.get("key") == target_key
    ]

    if not matched:
        raise MarketValidationError(
            ErrorCode.TARGET_BOOKMAKER_MISSING,
            f"Target bookmaker '{target_key}' missing from bookmakers list",
            event_id=event_id,
        )

    if len(matched) > 1:
        raise MarketValidationError(
            ErrorCode.DUPLICATE_BOOKMAKER,
            f"Duplicate entries found for target bookmaker '{target_key}' ({len(matched)} entries)",
            event_id=event_id,
        )

    return matched[0]


def validate_required_markets(
    markets: Any,
    event_id: str = "",
) -> Dict[str, List[Dict[str, Any]]]:
    """Ensure all four core market families (EU, AH, OU, BTTS) are present."""
    if not isinstance(markets, list):
        raise MarketValidationError(
            ErrorCode.MISSING_REQUIRED_MARKET,
            f"Expected bookmaker 'markets' to be a list, got {type(markets).__name__}",
            event_id=event_id,
        )

    market_groups: Dict[str, List[Dict[str, Any]]] = {}
    for m in markets:
        if isinstance(m, dict) and "key" in m:
            market_groups.setdefault(m["key"], []).append(m)

    # 1. European 1X2 (h2h)
    h2h_list = market_groups.get("h2h", [])
    if len(h2h_list) == 0:
        raise MarketValidationError(
            ErrorCode.MISSING_REQUIRED_MARKET,
            "Pinnacle bookmaker is missing required market: h2h (EU)",
            details={"missing_market": "h2h"},
            event_id=event_id,
        )
    if len(h2h_list) > 1:
        raise MarketValidationError(
            ErrorCode.INVALID_INPUT,
            f"Pinnacle bookmaker has duplicate 'h2h' markets ({len(h2h_list)})",
            event_id=event_id,
        )

    # 2. Both Teams To Score (btts)
    btts_list = market_groups.get("btts", [])
    if len(btts_list) == 0:
        raise MarketValidationError(
            ErrorCode.MISSING_REQUIRED_MARKET,
            "Pinnacle bookmaker is missing required market: btts",
            details={"missing_market": "btts"},
            event_id=event_id,
        )
    if len(btts_list) > 1:
        raise MarketValidationError(
            ErrorCode.INVALID_INPUT,
            f"Pinnacle bookmaker has duplicate 'btts' markets ({len(btts_list)})",
            event_id=event_id,
        )

    # 3. Asian Handicap family (spreads / alternate_spreads)
    has_ah = ("spreads" in market_groups) or ("alternate_spreads" in market_groups)
    if not has_ah:
        raise MarketValidationError(
            ErrorCode.MISSING_REQUIRED_MARKET,
            "Pinnacle bookmaker is missing required market family: spreads / alternate_spreads (AH)",
            details={"missing_market": "spreads"},
            event_id=event_id,
        )

    # 4. Over/Under family (totals / alternate_totals)
    has_ou = ("totals" in market_groups) or ("alternate_totals" in market_groups)
    if not has_ou:
        raise MarketValidationError(
            ErrorCode.MISSING_REQUIRED_MARKET,
            "Pinnacle bookmaker is missing required market family: totals / alternate_totals (OU)",
            details={"missing_market": "totals"},
            event_id=event_id,
        )

    return market_groups


def validate_decimal_odds(
    price: Any,
    context: str = "",
    event_id: str = "",
) -> float:
    """Enforce that decimal odds are numeric, strictly finite, not boolean, and > 1.0."""
    if isinstance(price, bool) or not isinstance(price, (int, float)):
        raise MarketValidationError(
            ErrorCode.INVALID_DECIMAL_ODDS,
            f"{context}Decimal odds must be a finite numeric float or int (got {price!r} of type {type(price).__name__})",
            details={"price": price, "context": context},
            event_id=event_id,
        )

    p = float(price)
    if not math.isfinite(p):
        raise MarketValidationError(
            ErrorCode.INVALID_DECIMAL_ODDS,
            f"{context}Decimal odds must be finite (got {price!r})",
            details={"price": price, "context": context},
            event_id=event_id,
        )

    if p <= 1.0:
        raise MarketValidationError(
            ErrorCode.INVALID_DECIMAL_ODDS,
            f"{context}Decimal odds must be strictly > 1.0 (got {p})",
            details={"price": p, "context": context},
            event_id=event_id,
        )

    return p


def validate_quarter_line(
    point: Any,
    context: str = "",
    event_id: str = "",
) -> float:
    """Enforce that handicap/total lines are integer multiples of 0.25."""
    if isinstance(point, bool) or not isinstance(point, (int, float)):
        raise MarketValidationError(
            ErrorCode.NON_QUARTER_GOAL_LINE,
            f"{context}Line point must be a finite numeric float or int (got {point!r} of type {type(point).__name__})",
            details={"point": point, "context": context},
            event_id=event_id,
        )

    p = float(point)
    if not math.isfinite(p):
        raise MarketValidationError(
            ErrorCode.NON_QUARTER_GOAL_LINE,
            f"{context}Line point must be finite (got {point!r})",
            details={"point": point, "context": context},
            event_id=event_id,
        )

    # Invariant: |4L - round(4L)| < 1e-9
    mult = p * 4.0
    if abs(mult - round(mult)) >= 1e-9:
        raise MarketValidationError(
            ErrorCode.NON_QUARTER_GOAL_LINE,
            f"{context}Line point must be an exact quarter-step multiple of 0.25 (got {p})",
            details={"point": p, "context": context},
            event_id=event_id,
        )

    # Normalize -0.0 to 0.0
    normalized = round(mult) / 4.0
    return 0.0 if normalized == 0.0 else normalized


def validate_eu_outcomes(
    outcomes: Any,
    home_team: str,
    away_team: str,
    event_id: str = "",
) -> Dict[str, Dict[str, Any]]:
    """Validate 1X2 outcomes: exactly three legs matching Home, Draw, Away with valid odds."""
    if not isinstance(outcomes, list):
        raise MarketValidationError(
            ErrorCode.INVALID_EU_OUTCOMES,
            f"EU outcomes must be a list, got {type(outcomes).__name__}",
            event_id=event_id,
        )

    expected = {home_team, away_team, "Draw"}
    by_name: Dict[str, Dict[str, Any]] = {}

    for o in outcomes:
        if not isinstance(o, dict):
            raise MarketValidationError(
                ErrorCode.INVALID_EU_OUTCOMES,
                f"EU outcome leg must be a dict, got {type(o).__name__}",
                event_id=event_id,
            )
        name = o.get("name")
        if not isinstance(name, str) or name not in expected:
            raise MarketValidationError(
                ErrorCode.INVALID_EU_OUTCOMES,
                f"Unexpected EU outcome leg name: {name!r} (expected one of {expected})",
                event_id=event_id,
            )
        if name in by_name:
            raise MarketValidationError(
                ErrorCode.INVALID_EU_OUTCOMES,
                f"Duplicate EU outcome leg for name: {name!r}",
                event_id=event_id,
            )
        validate_decimal_odds(o.get("price"), context=f"EU[{name}].price: ", event_id=event_id)
        by_name[name] = o

    if set(by_name.keys()) != expected or len(by_name) != 3:
        raise MarketValidationError(
            ErrorCode.INVALID_EU_OUTCOMES,
            f"EU market must contain exactly 3 outcomes {expected}, got {set(by_name.keys())}",
            event_id=event_id,
        )

    return by_name


def validate_btts_outcomes(
    outcomes: Any,
    event_id: str = "",
) -> Dict[str, Dict[str, Any]]:
    """Validate BTTS outcomes: exactly two legs matching 'Yes' and 'No' with valid odds."""
    if not isinstance(outcomes, list):
        raise MarketValidationError(
            ErrorCode.INVALID_BTTS_OUTCOMES,
            f"BTTS outcomes must be a list, got {type(outcomes).__name__}",
            event_id=event_id,
        )

    expected = {"Yes", "No"}
    by_name: Dict[str, Dict[str, Any]] = {}

    for o in outcomes:
        if not isinstance(o, dict):
            raise MarketValidationError(
                ErrorCode.INVALID_BTTS_OUTCOMES,
                f"BTTS outcome leg must be a dict, got {type(o).__name__}",
                event_id=event_id,
            )
        name = o.get("name")
        if not isinstance(name, str) or name not in expected:
            raise MarketValidationError(
                ErrorCode.INVALID_BTTS_OUTCOMES,
                f"Unexpected BTTS outcome leg name: {name!r} (expected one of {expected})",
                event_id=event_id,
            )
        if name in by_name:
            raise MarketValidationError(
                ErrorCode.INVALID_BTTS_OUTCOMES,
                f"Duplicate BTTS outcome leg for name: {name!r}",
                event_id=event_id,
            )
        validate_decimal_odds(o.get("price"), context=f"BTTS[{name}].price: ", event_id=event_id)
        by_name[name] = o

    if set(by_name.keys()) != expected or len(by_name) != 2:
        raise MarketValidationError(
            ErrorCode.INVALID_BTTS_OUTCOMES,
            f"BTTS market must contain exactly 2 outcomes {expected}, got {set(by_name.keys())}",
            event_id=event_id,
        )

    return by_name


def pair_and_validate_ah_market(
    market: Dict[str, Any],
    home_team: str,
    away_team: str,
    event_id: str = "",
) -> Dict[float, Tuple[Dict[str, Any], Dict[str, Any]]]:
    """Pair Home and Away legs for an Asian Handicap market.

    Home leg has point L, Away leg has point -L.
    Returns mapping of line L -> (home_leg, away_leg).
    """
    key = market.get("key", "spreads")
    outcomes = market.get("outcomes")
    if not isinstance(outcomes, list) or not outcomes:
        raise MarketValidationError(
            ErrorCode.UNPAIRED_AH_LINE,
            f"AH market '{key}' has missing or empty outcomes list",
            event_id=event_id,
        )

    home_legs: Dict[float, Dict[str, Any]] = {}
    away_legs: Dict[float, Dict[str, Any]] = {}

    for o in outcomes:
        if not isinstance(o, dict):
            raise MarketValidationError(
                ErrorCode.UNPAIRED_AH_LINE,
                f"AH outcome must be a dict, got {type(o).__name__}",
                event_id=event_id,
            )
        name = o.get("name")
        if name not in (home_team, away_team):
            raise MarketValidationError(
                ErrorCode.INVALID_INPUT,
                f"Unexpected AH outcome name: {name!r} (expected '{home_team}' or '{away_team}')",
                event_id=event_id,
            )

        validate_decimal_odds(o.get("price"), context=f"AH[{key}:{name}].price: ", event_id=event_id)
        line_val = validate_quarter_line(o.get("point"), context=f"AH[{key}:{name}].point: ", event_id=event_id)

        if name == home_team:
            if line_val in home_legs:
                raise MarketValidationError(
                    ErrorCode.INVALID_INPUT,
                    f"Duplicate AH Home leg at point {line_val} in market '{key}'",
                    event_id=event_id,
                )
            home_legs[line_val] = o
        else:
            # Away point is -L, so line from Home perspective is -Away point
            matched_line = -line_val
            matched_line = 0.0 if matched_line == 0.0 else matched_line
            if matched_line in away_legs:
                raise MarketValidationError(
                    ErrorCode.INVALID_INPUT,
                    f"Duplicate AH Away leg for Home line {matched_line} in market '{key}'",
                    event_id=event_id,
                )
            away_legs[matched_line] = o

    if not home_legs or set(home_legs.keys()) != set(away_legs.keys()):
        missing_away = set(home_legs.keys()) - set(away_legs.keys())
        missing_home = set(away_legs.keys()) - set(home_legs.keys())
        raise MarketValidationError(
            ErrorCode.UNPAIRED_AH_LINE,
            f"Unpaired AH lines in market '{key}': missing away opposite={list(missing_away)}, "
            f"missing home opposite={list(missing_home)}",
            details={
                "market_key": key,
                "missing_away_opposite": list(missing_away),
                "missing_home_opposite": list(missing_home),
            },
            event_id=event_id,
        )

    if key == "spreads" and len(home_legs) != 1:
        raise MarketValidationError(
            ErrorCode.INVALID_INPUT,
            f"Main market 'spreads' must have exactly 1 paired line, got {len(home_legs)}",
            event_id=event_id,
        )

    return {line: (home_legs[line], away_legs[line]) for line in home_legs}


def pair_and_validate_ou_market(
    market: Dict[str, Any],
    event_id: str = "",
) -> Dict[float, Tuple[Dict[str, Any], Dict[str, Any]]]:
    """Pair Over and Under legs for an Over/Under total goals market.

    Over leg has point L, Under leg has point L.
    Returns mapping of line L -> (over_leg, under_leg).
    """
    key = market.get("key", "totals")
    outcomes = market.get("outcomes")
    if not isinstance(outcomes, list) or not outcomes:
        raise MarketValidationError(
            ErrorCode.UNPAIRED_OU_LINE,
            f"OU market '{key}' has missing or empty outcomes list",
            event_id=event_id,
        )

    over_legs: Dict[float, Dict[str, Any]] = {}
    under_legs: Dict[float, Dict[str, Any]] = {}

    for o in outcomes:
        if not isinstance(o, dict):
            raise MarketValidationError(
                ErrorCode.UNPAIRED_OU_LINE,
                f"OU outcome must be a dict, got {type(o).__name__}",
                event_id=event_id,
            )
        name = o.get("name")
        if name not in ("Over", "Under"):
            raise MarketValidationError(
                ErrorCode.INVALID_INPUT,
                f"Unexpected OU outcome name: {name!r} (expected 'Over' or 'Under')",
                event_id=event_id,
            )

        validate_decimal_odds(o.get("price"), context=f"OU[{key}:{name}].price: ", event_id=event_id)
        line_val = validate_quarter_line(o.get("point"), context=f"OU[{key}:{name}].point: ", event_id=event_id)

        if line_val <= 0:
            raise MarketValidationError(
                ErrorCode.NON_QUARTER_GOAL_LINE,
                f"Total goals line must be strictly positive, got {line_val}",
                event_id=event_id,
            )

        if name == "Over":
            if line_val in over_legs:
                raise MarketValidationError(
                    ErrorCode.INVALID_INPUT,
                    f"Duplicate OU Over leg at point {line_val} in market '{key}'",
                    event_id=event_id,
                )
            over_legs[line_val] = o
        else:
            if line_val in under_legs:
                raise MarketValidationError(
                    ErrorCode.INVALID_INPUT,
                    f"Duplicate OU Under leg at point {line_val} in market '{key}'",
                    event_id=event_id,
                )
            under_legs[line_val] = o

    if not over_legs or set(over_legs.keys()) != set(under_legs.keys()):
        missing_under = set(over_legs.keys()) - set(under_legs.keys())
        missing_over = set(under_legs.keys()) - set(over_legs.keys())
        raise MarketValidationError(
            ErrorCode.UNPAIRED_OU_LINE,
            f"Unpaired OU lines in market '{key}': missing under={list(missing_under)}, missing over={list(missing_over)}",
            details={
                "market_key": key,
                "missing_under": list(missing_under),
                "missing_over": list(missing_over),
            },
            event_id=event_id,
        )

    if key == "totals" and len(over_legs) != 1:
        raise MarketValidationError(
            ErrorCode.INVALID_INPUT,
            f"Main market 'totals' must have exactly 1 paired line, got {len(over_legs)}",
            event_id=event_id,
        )

    return {line: (over_legs[line], under_legs[line]) for line in over_legs}


def devig_proportional(prices: List[float]) -> List[float]:
    """Calculate proportional de-juiced probabilities: q_i = (1 / o_i) / sum(1 / o)."""
    inv = [1.0 / p for p in prices]
    total_inv = sum(inv)
    return [x / total_inv for x in inv]
