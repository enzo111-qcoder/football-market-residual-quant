"""Beijing Single (BeiDan) core play probability aggregators and mappers.

Maps objective joint score distributions from MatchProbabilityAnalysis onto
the four core BeiDan terminal plays:
- Play 41: 胜平负 (SPF: 3, 1, 0)
- Play 42: 上下盘单双 (SXDS: 上单, 上双, 下单, 下双; Upper >= 3, Lower <= 2, 0 is strictly even)
- Play 43: 总进球数 (JQS: 0, 1, 2, 3, 4, 5, 6, 7+)
- Play 45: 单场比分 (BF: 25 discrete items)
"""

from __future__ import annotations

import math
from typing import Dict, List, Set, Tuple

from beidan.common.types import MatchProbabilityAnalysis

# ============================================================================
# Play Option Vocabularies & Invariants
# ============================================================================

PLAY_41_OPTIONS: Tuple[str, ...] = ("3", "1", "0")

PLAY_42_OPTIONS: Tuple[str, ...] = ("上单", "上双", "下单", "下双")

PLAY_43_OPTIONS: Tuple[str, ...] = ("0", "1", "2", "3", "4", "5", "6", "7+")

EXPLICIT_HOME_SCORES: Tuple[str, ...] = (
    "1:0", "2:0", "2:1", "3:0", "3:1", "3:2", "4:0", "4:1", "4:2"
)

EXPLICIT_DRAW_SCORES: Tuple[str, ...] = (
    "0:0", "1:1", "2:2", "3:3"
)

EXPLICIT_AWAY_SCORES: Tuple[str, ...] = (
    "0:1", "0:2", "1:2", "0:3", "1:3", "2:3", "0:4", "1:4", "2:4"
)

PLAY_45_OPTIONS: Tuple[str, ...] = (
    *EXPLICIT_HOME_SCORES,
    "胜其它",
    *EXPLICIT_DRAW_SCORES,
    "平其它",
    *EXPLICIT_AWAY_SCORES,
    "负其它",
)

EXPLICIT_SCORES_SET: Set[str] = set(
    EXPLICIT_HOME_SCORES + EXPLICIT_DRAW_SCORES + EXPLICIT_AWAY_SCORES
)


# ============================================================================
# Single-Scoreline Projection Functions
# ============================================================================


def map_scoreline_to_spf(home: int, away: int) -> str:
    """Project a scoreline (h, a) to Play 41 (胜平负) outcome: '3', '1', or '0'."""
    if home > away:
        return "3"
    elif home == away:
        return "1"
    else:
        return "0"


def map_scoreline_to_sxds(home: int, away: int) -> str:
    """Project a scoreline (h, a) to Play 42 (上下盘单双) quadrant.

    Official Rule:
    - Upper (上盘): total goals T >= 3.
      * T odd  -> 上单 (3, 5, 7, ...)
      * T even -> 上双 (4, 6, 8, ...)
    - Lower (下盘): total goals T <= 2.
      * T odd  -> 下单 (T = 1)
      * T even -> 下双 (T = 0 or 2; 0 is strictly even)
    """
    total = home + away
    if total >= 3:
        return "上单" if (total % 2 == 1) else "上双"
    else:
        return "下单" if (total % 2 == 1) else "下双"


def map_total_goals_to_jqs(total: int) -> str:
    """Project total goals T to Play 43 (总进球数) bin: '0'..'6' or '7+'."""
    if total < 0:
        raise ValueError(f"Total goals cannot be negative: {total}")
    if total <= 6:
        return str(total)
    return "7+"


def map_scoreline_to_bf(home: int, away: int) -> str:
    """Project a scoreline (h, a) to one of the 25 Play 45 (单场比分) items."""
    score_str = f"{home}:{away}"
    if score_str in EXPLICIT_SCORES_SET:
        return score_str
    if home > away:
        return "胜其它"
    elif home == away:
        return "平其它"
    else:
        return "负其它"


# ============================================================================
# Probability Distribution Mappers
# ============================================================================


def _extract_distribution(
    analysis: MatchProbabilityAnalysis,
) -> Dict[Tuple[int, int], float]:
    """Extract and validate joint score distribution from MatchProbabilityAnalysis."""
    if not isinstance(analysis, MatchProbabilityAnalysis):
        raise TypeError(
            f"Expected MatchProbabilityAnalysis, got {type(analysis).__name__}"
        )

    dist = analysis.full_joint_distribution
    if not dist:
        # Fallback to score_matrix_11x11 if full_joint_distribution is empty
        matrix = analysis.score_matrix_11x11
        if matrix and len(matrix) > 0:
            dist = {
                (h, a): float(matrix[h][a])
                for h in range(len(matrix))
                for a in range(len(matrix[h]))
            }
        else:
            raise ValueError("No joint probability distribution available in analysis")

    # Validate probabilities
    total_p = 0.0
    for (h, a), p in dist.items():
        if math.isnan(p) or math.isinf(p) or p < -1e-12:
            raise ValueError(f"Invalid probability at ({h}, {a}): {p}")
        total_p += max(0.0, p)

    if total_p <= 0.0 or abs(total_p - 1.0) > 0.05:
        raise ValueError(f"Joint distribution sum deviates excessively from 1.0: {total_p}")

    return dist


def map_play_41_spf(analysis: MatchProbabilityAnalysis) -> Dict[str, float]:
    """Map joint distribution to Play 41 (胜平负) probabilities: {'3', '1', '0'}."""
    dist = _extract_distribution(analysis)
    p3 = 0.0
    p1 = 0.0
    p0 = 0.0

    for (h, a), p in dist.items():
        prob = max(0.0, p)
        if h > a:
            p3 += prob
        elif h == a:
            p1 += prob
        else:
            p0 += prob

    total = p3 + p1 + p0
    if total > 0.0 and abs(total - 1.0) > 1e-15:
        p3 /= total
        p1 /= total
        p0 /= total

    return {"3": float(p3), "1": float(p1), "0": float(p0)}


def map_play_42_sxds(analysis: MatchProbabilityAnalysis) -> Dict[str, float]:
    """Map joint distribution to Play 42 (上下盘单双) 4 quadrants."""
    dist = _extract_distribution(analysis)
    quadrants = {opt: 0.0 for opt in PLAY_42_OPTIONS}

    for (h, a), p in dist.items():
        prob = max(0.0, p)
        quad = map_scoreline_to_sxds(h, a)
        quadrants[quad] += prob

    total = sum(quadrants.values())
    if total > 0.0 and abs(total - 1.0) > 1e-15:
        for k in quadrants:
            quadrants[k] /= total

    return {k: float(quadrants[k]) for k in PLAY_42_OPTIONS}


def map_play_43_jqs(analysis: MatchProbabilityAnalysis) -> Dict[str, float]:
    """Map joint distribution to Play 43 (总进球数) 8 bins: '0'..'6', '7+'."""
    dist = _extract_distribution(analysis)
    bins = {opt: 0.0 for opt in PLAY_43_OPTIONS}

    for (h, a), p in dist.items():
        prob = max(0.0, p)
        bin_key = map_total_goals_to_jqs(h + a)
        bins[bin_key] += prob

    total = sum(bins.values())
    if total > 0.0 and abs(total - 1.0) > 1e-15:
        for k in bins:
            bins[k] /= total

    return {k: float(bins[k]) for k in PLAY_43_OPTIONS}


def map_play_45_bf(analysis: MatchProbabilityAnalysis) -> Dict[str, float]:
    """Map joint distribution to Play 45 (单场比分) 25 discrete options."""
    dist = _extract_distribution(analysis)
    items = {opt: 0.0 for opt in PLAY_45_OPTIONS}

    for (h, a), p in dist.items():
        prob = max(0.0, p)
        bf_key = map_scoreline_to_bf(h, a)
        items[bf_key] += prob

    total = sum(items.values())
    if total > 0.0 and abs(total - 1.0) > 1e-15:
        for k in items:
            items[k] /= total

    return {k: float(items[k]) for k in PLAY_45_OPTIONS}


# ============================================================================
# Metric & Ranking Utilities
# ============================================================================


def compute_distribution_entropy(probs: Dict[str, float]) -> float:
    """Calculate Shannon entropy H = -sum(p * ln(p)) of a probability distribution."""
    h = 0.0
    for p in probs.values():
        if p > 1e-12:
            h -= p * math.log(p)
    return float(h)


def rank_play_options(probs: Dict[str, float]) -> List[Tuple[str, float]]:
    """Rank play options in descending order of probability with deterministic tie-breaking."""
    return sorted(probs.items(), key=lambda item: (-item[1], item[0]))
