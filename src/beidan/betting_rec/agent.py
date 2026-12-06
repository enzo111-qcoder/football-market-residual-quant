"""Betting Recommendation Agent (R3).

Ingests objective MatchProbabilityAnalysis from Match Analysis Agent,
projects probabilities onto Chinese Sports Lottery Beijing Single (BeiDan)
plays (41, 42, 43, 45) under 0-handicap and no-live-SP assumptions,
and generates compliant physical terminal recommendation tickets.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from beidan.common.types import (
    BeiDanRecommendationReport,
    MatchProbabilityAnalysis,
    TerminalTicket,
)
from beidan.betting_rec.mapper import (
    compute_distribution_entropy,
    map_play_41_spf,
    map_play_42_sxds,
    map_play_43_jqs,
    map_play_45_bf,
    rank_play_options,
)
from beidan.betting_rec.ticket import (
    PLAY_CODE_MAP,
    create_terminal_ticket,
    validate_terminal_ticket,
)

DEFAULT_PLAY_CODES: Sequence[str] = ("41", "42", "43", "45")


class BettingRecAgent:
    """Agent producing terminal recommendation tickets for Beijing Single plays."""

    def __init__(
        self,
        default_play_codes: Optional[Sequence[str]] = None,
        hedging_threshold: float = 0.08,
    ) -> None:
        self.default_play_codes = tuple(default_play_codes or DEFAULT_PLAY_CODES)
        self.hedging_threshold = hedging_threshold

    def recommend(
        self,
        analysis: MatchProbabilityAnalysis,
        play_codes: Optional[Sequence[str]] = None,
        include_dual: bool = True,
    ) -> BeiDanRecommendationReport:
        """Generate terminal recommendation tickets for the given match analysis.

        Parameters
        ----------
        analysis : MatchProbabilityAnalysis
            Objective match probability analysis containing joint distributions.
        play_codes : Optional[Sequence[str]]
            Subset of play codes to generate tickets for: '41', '42', '43', '45'.
            Defaults to all four core plays.
        include_dual : bool
            Whether to include Top-2 dual hedging coverage tickets alongside Top-1.

        Returns
        -------
        BeiDanRecommendationReport
            Structured recommendation bundle containing compliant terminal tickets.
        """
        if not isinstance(analysis, MatchProbabilityAnalysis):
            raise TypeError(
                f"Expected MatchProbabilityAnalysis, got {type(analysis).__name__}"
            )

        active_codes = list(play_codes if play_codes is not None else self.default_play_codes)
        for code in active_codes:
            if code not in PLAY_CODE_MAP:
                raise ValueError(f"Unsupported BeiDan play code: {code}")

        tickets: List[TerminalTicket] = []
        audit: Dict[str, Any] = {
            "hedging_threshold": self.hedging_threshold,
            "play_audits": {},
        }

        for code in active_codes:
            if code == "41":
                probs = map_play_41_spf(analysis)
            elif code == "42":
                probs = map_play_42_sxds(analysis)
            elif code == "43":
                probs = map_play_43_jqs(analysis)
            elif code == "45":
                probs = map_play_45_bf(analysis)
            else:
                raise ValueError(f"Unknown play code: {code}")

            ranked = rank_play_options(probs)
            top1_opt, top1_prob = ranked[0]
            top2_opt, top2_prob = ranked[1]
            gap = top1_prob - top2_prob
            entropy = compute_distribution_entropy(probs)

            # 1. Top-1 modal single ticket (1 unit / 2 CNY)
            single_ticket = create_terminal_ticket(
                event_id=analysis.event_id,
                match_name=analysis.match_name,
                play_code=code,
                selection_type="SINGLE",
                selected_options=[top1_opt],
                model_probabilities=probs,
            )
            assert validate_terminal_ticket(single_ticket), f"Generated invalid single ticket for play {code}"
            tickets.append(single_ticket)

            # 2. Top-2 dual hedging ticket (2 units / 4 CNY)
            if include_dual:
                dual_ticket = create_terminal_ticket(
                    event_id=analysis.event_id,
                    match_name=analysis.match_name,
                    play_code=code,
                    selection_type="DUAL",
                    selected_options=[top1_opt, top2_opt],
                    model_probabilities=probs,
                )
                assert validate_terminal_ticket(dual_ticket), f"Generated invalid dual ticket for play {code}"
                tickets.append(dual_ticket)

            audit["play_audits"][code] = {
                "entropy": entropy,
                "top1_option": top1_opt,
                "top1_probability": top1_prob,
                "top2_option": top2_opt,
                "top2_probability": top2_prob,
                "confidence_gap": gap,
                "hedging_triggered": bool(gap < self.hedging_threshold),
                "total_coverage_top1": top1_prob,
                "total_coverage_top2": top1_prob + top2_prob,
            }

        return BeiDanRecommendationReport(
            event_id=analysis.event_id,
            match_name=analysis.match_name,
            kickoff_time=analysis.kickoff_time,
            tickets=tuple(tickets),
            audit=audit,
        )
