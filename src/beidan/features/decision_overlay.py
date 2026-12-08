"""Empirically validated Top-5 League Feature Decision Overlay (Module 6, v1.2).

This module NEVER modifies the underlying Pinnacle de-vigged + Liquidity probabilities
produced by MatchAnalysisAgent. Instead, it consumes those calibrated probabilities
plus pre-match structural features validated across 10 seasons (16/17-25/26, 17,068 matches)
to drive post-table summary decisions:
  1. Confidence-tier routing:
       - Strong Anchor (>=68%)
       - Marginal Favorite Caution (65%-68%)
       - Anti-Blowout Zone (50%-65%)
       - Balanced Chaos (<50%)
  2. Tie-breaker ranking when candidate matches sit in the same probability band.
  3. Fat-tail pruning (flagging Bundesliga high-total fixtures for Total Goals / Exact Score).

Empirical foundation (10-season dual-era audit & controlled band fav_prob in [52%, 62%]):
  - Low O/U2.5 (<50%) vs High O/U2.5 (>=58%): anti-blowout 73.7% vs 64.7% (+9.0pp, n=1,785)
  - SP1/I1 vs D1 (10 seasons, 16/17-25/26): 71.3% (n=1,587) vs 63.0% (n=605) (+8.3pp across both eras)
  - Underdog SoT-better vs Fav SoT-dominant: anti-blowout 72.5% vs 67.8% (+4.7pp)
  - Home mid-fav vs Away mid-fav: anti-blowout 70.4% vs 66.2% (+4.2pp)
  - Retired/Excluded:
      * rest_diff: excluded due to UCL-elite selection bias.
      * is_post_intl_break: retired to 0.0 weight in v1.2 after 10-season check (n=1,568;
        band n=344) showed era-sign flip (-4.8pp in 16-21 vs +1.5pp in 21-26) and noisy +0.90pp tail lift.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from beidan.common.types import MatchProbabilityAnalysis

LEAGUE_DISPLAY: Dict[str, str] = {
    "E0": "Premier League",
    "D1": "Bundesliga",
    "I1": "Serie A",
    "SP1": "La Liga",
    "F1": "Ligue 1",
    "OTHER": "Other",
}


@dataclass(frozen=True)
class MatchFeatureContext:
    """Pre-match structural feature context for a single match."""

    league_code: str = "OTHER"  # One of E0, D1, I1, SP1, F1, OTHER
    # Retained for API backward compatibility; zero-weighted in v1.2 after 10Y falsification.
    is_post_intl_break: bool = False
    # Optional Proxy-xG (recent 5-match avg SoT diff: favorite minus underdog)
    fav_sot_diff_5_advantage: Optional[float] = None


@dataclass(frozen=True)
class DecisionOverlayResult:
    """Structured decision summary output for one match (Module 6)."""

    event_id: str
    match_name: str
    league_code: str
    fav_side: str  # "home" or "away"
    fav_prob: float
    p_over25: float
    model_blowout_prob: float  # P(favorite wins by >= 2)
    model_one_goal_prob: float  # P(favorite wins by == 1)
    model_anti_blowout_prob: float  # P(favorite wins by <= 1)
    tier: str  # "strong_anchor" | "marginal_favorite" | "anti_blowout_zone" | "balanced_chaos"
    tier_label: str
    anti_blowout_score: float  # Empirical structural score for tie-breaking
    tie_breaker_index: float  # model_anti_blowout_prob + 0.015 * anti_blowout_score
    direction_verdict: str
    prune_totals_and_scores: bool
    feature_reasons: List[str] = field(default_factory=list)


def _extract_margin_probs(analysis: MatchProbabilityAnalysis) -> Tuple[str, float, float, float, float, float]:
    """Compute favorite side, fav_prob, p_over25, blowout(>=2), one_goal(==1), anti_blowout(<=1)."""
    p_h = float(analysis.derived_1x2["H"])
    p_a = float(analysis.derived_1x2["A"])
    fav_side = "home" if p_h >= p_a else "away"
    fav_prob = max(p_h, p_a)

    p_over25 = sum(
        float(v)
        for k, v in analysis.derived_total_goals.items()
        if str(k) == "7+" or (str(k).isdigit() and int(k) >= 3)
    )

    mat = analysis.score_matrix_11x11
    p_blowout = 0.0
    p_one_goal = 0.0
    total_mass = 0.0
    for hg in range(len(mat)):
        for ag in range(len(mat[hg])):
            prob = float(mat[hg][ag])
            total_mass += prob
            margin = (hg - ag) if fav_side == "home" else (ag - hg)
            if margin >= 2:
                p_blowout += prob
            elif margin == 1:
                p_one_goal += prob

    if total_mass > 0.0:
        p_blowout /= total_mass
        p_one_goal /= total_mass
    p_anti_blowout = max(0.0, min(1.0, 1.0 - p_blowout))
    return fav_side, fav_prob, p_over25, p_blowout, p_one_goal, p_anti_blowout


def evaluate_match_decision(
    analysis: MatchProbabilityAnalysis,
    context: Optional[MatchFeatureContext] = None,
) -> DecisionOverlayResult:
    """Evaluate empirically validated structural features for post-table decision making."""
    ctx = context or MatchFeatureContext()
    lg = ctx.league_code.upper() if ctx.league_code else "OTHER"
    if lg not in LEAGUE_DISPLAY:
        lg = "OTHER"

    fav_side, fav_prob, p_over25, p_blowout, p_one_goal, p_anti_blowout = _extract_margin_probs(analysis)

    score = 0.0
    reasons: List[str] = []

    # 1. Total goals expectation (strongest controlled differentiator: +9.0pp)
    if p_over25 < 0.50:
        score += 2.0
        reasons.append(f"Low total expectation (P(O2.5)={p_over25:.1%}<50%, anti-blowout +2.0)")
    elif p_over25 >= 0.58:
        score -= 2.0
        reasons.append(f"High total expectation (P(O2.5)={p_over25:.1%}>=58%, blowout risk -2.0)")
    else:
        reasons.append(f"Neutral total expectation (P(O2.5)={p_over25:.1%})")

    # 2. League structural gene (+8.3pp SP1/I1 vs D1 across 10 full seasons)
    if lg in ("SP1", "I1"):
        score += 1.5
        reasons.append(f"{LEAGUE_DISPLAY[lg]} low-blowout structural regime (+1.5)")
    elif lg == "D1":
        score -= 1.5
        reasons.append("Bundesliga high-blowout / fat-tail regime (-1.5)")
    elif lg in ("E0", "F1"):
        reasons.append(f"{LEAGUE_DISPLAY[lg]} neutral league regime (0.0)")

    # 3. Post-international-break (retired in v1.2 after 10-season check showed noise)
    if ctx.is_post_intl_break:
        reasons.append("Post-international-break flag (zero-weighted in v1.2 after 10-season falsification)")

    # 4. Recent 5-match SoT dominance (Proxy-xG, +4.7pp controlled gap)
    if ctx.fav_sot_diff_5_advantage is not None:
        if ctx.fav_sot_diff_5_advantage <= -1.0:
            score += 1.0
            reasons.append(f"Underdog SoT advantage over last 5 ({ctx.fav_sot_diff_5_advantage:+.1f}/g, +1.0)")
        elif ctx.fav_sot_diff_5_advantage >= 1.5:
            score -= 0.5
            reasons.append(f"Favorite SoT dominance over last 5 ({ctx.fav_sot_diff_5_advantage:+.1f}/g, -0.5)")

    # 5. Venue structural adjustment inside mid-tier favorites (+4.2pp Home vs Away)
    if 0.50 <= fav_prob < 0.65:
        if fav_side == "home":
            score += 0.5
            reasons.append("Home mid-tier favorite structural stability (+0.5)")
        else:
            score -= 0.5
            reasons.append("Away mid-tier favorite elevated blowout propensity (-0.5)")

    # Fat-tail pruning rule (strictly Bundesliga + high total >= 58% O2.5 in v1.2)
    prune_totals = bool(lg == "D1" and p_over25 >= 0.58)
    if prune_totals:
        reasons.append("Fat-tail pruning triggered: exclude Total Goals & Exact Score Top-2")

    # Confidence tier & actionable verdict (v1.2 aligned to >=68% Strong Anchor)
    if fav_prob >= 0.68:
        tier = "strong_anchor"
        tier_label = "Strong Anchor (>=68%)"
        verdict = "Primary straight-win anchor candidate (77.0% 10Y hit rate; do not fade)"
    elif fav_prob >= 0.65:
        tier = "marginal_favorite"
        tier_label = "Marginal Favorite (65%-68%)"
        verdict = "Transition band below 68% anchor cutoff; require positive cross-book EV"
    elif fav_prob >= 0.50:
        tier = "anti_blowout_zone"
        tier_label = "Anti-Blowout Zone (50%-65%)"
        if score >= 1.5:
            verdict = "Preferred anti-blowout candidate (structural tailwind)"
        elif score >= -1.0:
            verdict = "Neutral anti-blowout candidate (rank by tie-breaker index)"
        elif p_anti_blowout >= 0.68:
            verdict = "Strong base probability despite structural headwind (caution sizing)"
        else:
            verdict = "High blowout risk (structural headwind; downgrade or skip)"
    else:
        tier = "balanced_chaos"
        tier_label = "Balanced / Chaos (<50%)"
        verdict = "Near coin-flip (skip directional 1X2; act only on verified cross-book EV)"

    tie_breaker_index = p_anti_blowout + 0.015 * score

    return DecisionOverlayResult(
        event_id=analysis.event_id,
        match_name=analysis.match_name,
        league_code=lg,
        fav_side=fav_side,
        fav_prob=fav_prob,
        p_over25=p_over25,
        model_blowout_prob=p_blowout,
        model_one_goal_prob=p_one_goal,
        model_anti_blowout_prob=p_anti_blowout,
        tier=tier,
        tier_label=tier_label,
        anti_blowout_score=round(score, 2),
        tie_breaker_index=round(tie_breaker_index, 4),
        direction_verdict=verdict,
        prune_totals_and_scores=prune_totals,
        feature_reasons=reasons,
    )


def rank_candidates_for_summary(
    analyses: Sequence[MatchProbabilityAnalysis],
    contexts: Optional[Dict[str, MatchFeatureContext]] = None,
) -> Dict[str, List[DecisionOverlayResult]]:
    """Evaluate a batch of matches and partition/rank them for Module 6 summary."""
    ctx_map = contexts or {}
    results = [
        evaluate_match_decision(m, ctx_map.get(m.event_id) or ctx_map.get(m.match_name))
        for m in analyses
    ]
    anchors = sorted(
        [r for r in results if r.tier == "strong_anchor"],
        key=lambda r: r.fav_prob,
        reverse=True,
    )
    marginals = sorted(
        [r for r in results if r.tier == "marginal_favorite"],
        key=lambda r: r.fav_prob,
        reverse=True,
    )
    anti_blowouts = sorted(
        [r for r in results if r.tier == "anti_blowout_zone"],
        key=lambda r: (r.tie_breaker_index, r.anti_blowout_score),
        reverse=True,
    )
    balanced = sorted(
        [r for r in results if r.tier == "balanced_chaos"],
        key=lambda r: r.fav_prob,
        reverse=True,
    )
    return {
        "anchors": anchors,
        "marginal_favorites": marginals,
        "anti_blowouts": anti_blowouts,
        "balanced": balanced,
        "all": anchors + marginals + anti_blowouts + balanced,
    }


def format_module6_summary(ranked: Dict[str, List[DecisionOverlayResult]]) -> str:
    """Render standardized Markdown for Module 6 (Feature-Driven Summary & Tie-Breaker)."""
    lines: List[str] = [
        "### Module 6: Feature-Driven Decision Overlay & Tie-Breaker",
        "",
        "| Priority / Tier | Match | League | Fav Prob | Model Anti-Blowout | Structural Score | Fat-Tail Prune | Verdict |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for group_key, prefix in [
        ("anchors", "Anchor"),
        ("marginal_favorites", "Marginal"),
        ("anti_blowouts", "Anti-Blowout"),
        ("balanced", "Balanced"),
    ]:
        for idx, r in enumerate(ranked.get(group_key, []), start=1):
            prune_tag = "PRUNE Totals/CS" if r.prune_totals_and_scores else "Normal"
            lines.append(
                f"| {prefix} #{idx} | **{r.match_name}** | {LEAGUE_DISPLAY[r.league_code]} "
                f"| {r.fav_prob:.1%} | {r.model_anti_blowout_prob:.1%} "
                f"| `{r.anti_blowout_score:+.1f}` | {prune_tag} | {r.direction_verdict} |"
            )

    lines.append("")
    lines.append("**Feature Rationale**:")
    for r in ranked.get("all", []):
        reason_str = "; ".join(r.feature_reasons)
        lines.append(f"- **{r.match_name}**: {reason_str}.")
    return "\n".join(lines)
