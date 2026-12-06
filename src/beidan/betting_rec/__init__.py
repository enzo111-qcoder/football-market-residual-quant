"""Beijing Single (BeiDan) Betting Recommendation Agent package.

R3 & R6 implementation for Chinese Sports Lottery Beijing Single (BeiDan):
- Plays 41, 42, 43, 45 mapping and probability aggregation.
- Physical terminal ticket generation and compliance validation.
- Historical scoreline backfill evaluation.
"""

from __future__ import annotations

from beidan.common.types import (
    BeiDanRecommendationReport,
    TerminalTicket,
)
from beidan.betting_rec.agent import BettingRecAgent
from beidan.betting_rec.backfill import (
    evaluate_backfill_predictions,
    evaluate_batch_backfill,
    load_backfill_truth,
)
from beidan.betting_rec.mapper import (
    PLAY_41_OPTIONS,
    PLAY_42_OPTIONS,
    PLAY_43_OPTIONS,
    PLAY_45_OPTIONS,
    compute_distribution_entropy,
    map_play_41_spf,
    map_play_42_sxds,
    map_play_43_jqs,
    map_play_45_bf,
    map_scoreline_to_bf,
    map_scoreline_to_spf,
    map_scoreline_to_sxds,
    map_total_goals_to_jqs,
    rank_play_options,
)
from beidan.betting_rec.ticket import (
    create_terminal_ticket,
    format_ticket_notation,
    validate_terminal_ticket,
)

__all__ = [
    "BeiDanRecommendationReport",
    "BettingRecAgent",
    "PLAY_41_OPTIONS",
    "PLAY_42_OPTIONS",
    "PLAY_43_OPTIONS",
    "PLAY_45_OPTIONS",
    "TerminalTicket",
    "compute_distribution_entropy",
    "create_terminal_ticket",
    "evaluate_backfill_predictions",
    "evaluate_batch_backfill",
    "format_ticket_notation",
    "load_backfill_truth",
    "map_play_41_spf",
    "map_play_42_sxds",
    "map_play_43_jqs",
    "map_play_45_bf",
    "map_scoreline_to_bf",
    "map_scoreline_to_spf",
    "map_scoreline_to_sxds",
    "map_total_goals_to_jqs",
    "rank_play_options",
    "validate_terminal_ticket",
]
