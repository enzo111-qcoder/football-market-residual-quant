"""Beijing Single (BeiDan) physical terminal ticket compliance and validation.

Enforces physical terminal ticketing constraints:
- Strictly single-match per ticket (no cross-match parlays).
- Strictly single-play per ticket (no cross-play option mixing).
- Exact option vocabulary per play code (41, 42, 43, 45).
- Single ticket is 1 unit / 2 CNY; Dual ticket is 2 units / 4 CNY.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Sequence, Set

from beidan.common.types import TerminalTicket
from beidan.betting_rec.mapper import (
    PLAY_41_OPTIONS,
    PLAY_42_OPTIONS,
    PLAY_43_OPTIONS,
    PLAY_45_OPTIONS,
)

# ============================================================================
# Play Code Metadata and Vocabulary Lookup
# ============================================================================

PLAY_CODE_MAP: Dict[str, str] = {
    "41": "胜平负",
    "42": "上下盘单双",
    "43": "总进球数",
    "45": "单场比分",
}

ALLOWED_OPTIONS_MAP: Dict[str, Set[str]] = {
    "41": set(PLAY_41_OPTIONS),
    "42": set(PLAY_42_OPTIONS),
    "43": set(PLAY_43_OPTIONS),
    "45": set(PLAY_45_OPTIONS),
}

# Multi-event separator pattern (comma, semicolon, plus, pipe, slash)
_MULTI_EVENT_RE = re.compile(r"[,;+|/]")


# ============================================================================
# Ticket Formatting and Generation
# ============================================================================


def format_ticket_notation(
    match_name: str,
    play_code: str,
    selected_options: Sequence[str],
) -> str:
    """Format standardized ticket notation for BeiDan physical printout."""
    if play_code == "41":
        label_map = {"3": "胜(3)", "1": "平(1)", "0": "负(0)"}
        formatted = "+".join(label_map.get(opt, opt) for opt in selected_options)
    elif play_code == "42":
        formatted = "+".join(selected_options)
    elif play_code == "43":
        formatted = "+".join(f"{opt}球" if opt != "7+" else "7+球" for opt in selected_options)
    elif play_code == "45":
        formatted = "+".join(selected_options)
    else:
        formatted = "+".join(selected_options)

    return f"[{play_code}] {match_name}: {formatted}"


def create_terminal_ticket(
    event_id: str,
    match_name: str,
    play_code: str,
    selection_type: str,
    selected_options: List[str],
    model_probabilities: Dict[str, float],
    ticket_notation: Optional[str] = None,
) -> TerminalTicket:
    """Factory creating a compliant TerminalTicket object."""
    if play_code not in PLAY_CODE_MAP:
        raise ValueError(f"Unsupported play code: {play_code}")

    play_name = PLAY_CODE_MAP[play_code]
    sel_type = selection_type.upper()

    if sel_type == "SINGLE":
        unit_count = 1
        stake_cny = 2
    elif sel_type == "DUAL":
        unit_count = 2
        stake_cny = 4
    else:
        raise ValueError(f"Invalid selection type for terminal ticket: {selection_type}")

    total_coverage = float(sum(model_probabilities.get(opt, 0.0) for opt in selected_options))

    notation = ticket_notation or format_ticket_notation(
        match_name=match_name,
        play_code=play_code,
        selected_options=selected_options,
    )

    return TerminalTicket(
        event_id=event_id,
        match_name=match_name,
        play_code=play_code,
        play_name=play_name,
        selection_type=sel_type,
        selected_options=list(selected_options),
        model_probabilities=dict(model_probabilities),
        total_coverage=total_coverage,
        ticket_notation=notation,
        unit_count=unit_count,
        stake_cny=stake_cny,
    )


# ============================================================================
# Terminal Ticket Compliance Validator
# ============================================================================


def validate_terminal_ticket(ticket: Any) -> bool:
    """Validate that a TerminalTicket strictly complies with physical terminal rules.

    Validation Criteria:
    1. Must be an instance of TerminalTicket.
    2. play_code must be one of {'41', '42', '43', '45'}.
    3. play_name must match the canonical Chinese name of play_code.
    4. event_id must be a non-empty string and represent exactly one match (no parlays).
    5. selection_type must be 'SINGLE' or 'DUAL'.
    6. selected_options must be non-empty and unique.
    7. Length of selected_options must equal 1 for 'SINGLE' and 2 for 'DUAL'.
    8. Stake and units:
       - 'SINGLE': unit_count == 1, stake_cny == 2.
       - 'DUAL': unit_count == 2, stake_cny == 4.
    9. All selected options must belong to the permitted vocabulary of the play_code.
    10. No cross-play option contamination.
    11. ticket_notation must be a non-empty string.
    12. total_coverage must be positive and <= 1.0001.

    Returns
    -------
    bool
        True if the ticket is 100% compliant, False otherwise.
    """
    if not isinstance(ticket, TerminalTicket):
        return False

    # 1. Play code validation
    if ticket.play_code not in PLAY_CODE_MAP:
        return False

    # 2. Play name canonical alignment
    if ticket.play_name != PLAY_CODE_MAP[ticket.play_code]:
        return False

    # 3. Match ID: single match only
    if not isinstance(ticket.event_id, str) or not ticket.event_id.strip():
        return False
    if _MULTI_EVENT_RE.search(ticket.event_id.strip()):
        return False

    # 4. Selection type
    if ticket.selection_type not in ("SINGLE", "DUAL"):
        return False

    # 5. Options list
    if not isinstance(ticket.selected_options, (list, tuple)):
        return False
    if len(ticket.selected_options) == 0:
        return False
    # Uniqueness
    if len(set(ticket.selected_options)) != len(ticket.selected_options):
        return False

    # 6. Type and option count alignment
    expected_count = 1 if ticket.selection_type == "SINGLE" else 2
    if len(ticket.selected_options) != expected_count:
        return False

    # 7. Units and stake alignment
    if not (isinstance(ticket.unit_count, int) and not isinstance(ticket.unit_count, bool)):
        return False
    if not (isinstance(ticket.stake_cny, int) and not isinstance(ticket.stake_cny, bool)):
        return False
    expected_units = 1 if ticket.selection_type == "SINGLE" else 2
    expected_stake = 2 if ticket.selection_type == "SINGLE" else 4
    if ticket.unit_count != expected_units or ticket.stake_cny != expected_stake:
        return False

    # 8. Permitted vocabulary and no cross-play mixing
    allowed = ALLOWED_OPTIONS_MAP[ticket.play_code]
    for opt in ticket.selected_options:
        if not isinstance(opt, str) or opt not in allowed:
            return False

    # 9. Ticket notation
    if not isinstance(ticket.ticket_notation, str) or not ticket.ticket_notation.strip():
        return False

    # 10. Total coverage bounds
    if not isinstance(ticket.total_coverage, (int, float)) or isinstance(ticket.total_coverage, bool):
        return False
    if math.isnan(ticket.total_coverage):
        return False
    if ticket.total_coverage <= 0.0 or ticket.total_coverage > 1.0001:
        return False

    return True
