"""Top-5 European Leagues Feature Engineering, Backtesting & Decision Overlay."""

from beidan.features.decision_overlay import (
    DecisionOverlayResult,
    MatchFeatureContext,
    evaluate_match_decision,
    format_module6_summary,
    rank_candidates_for_summary,
)
from beidan.features.loader import DEFAULT_SEASONS, LEAGUES, download_all_seasons, load_historical_matches

__all__ = [
    "LEAGUES",
    "DEFAULT_SEASONS",
    "download_all_seasons",
    "load_historical_matches",
    "MatchFeatureContext",
    "DecisionOverlayResult",
    "evaluate_match_decision",
    "rank_candidates_for_summary",
    "format_module6_summary",
]
