"""Empirically validated Top-5 League Feature Decision Overlay (Module 6).

This module NEVER modifies the underlying Pinnacle Shin + Liquidity probabilities
produced by MatchAnalysisAgent. Instead, it consumes those calibrated probabilities
plus pre-match structural features validated on 8,058 Top-5 League matches (21/22-25/26)
to drive post-table summary decisions:
  1. Confidence-tier routing (Anchor >=65% vs Anti-Blowout Zone 50-65% vs Balanced <50%).
  2. Tie-breaker ranking when candidate matches sit in the same probability band.
  3. Play pruning (flagging fat-tail rounds where Total Goals / Exact Score should be skipped).

Empirical foundation (controlled band fav_prob in [52%, 62%], n=1,785):
  - Low O/U2.5 (<50%) vs High O/U2.5 (>=58%): anti-blowout 73.7% vs 64.7% (+9.0pp)
  - SP1/I1 vs D1: anti-blowout 71.7% vs 65.8% (+5.9pp), one-goal 29.9% vs 23.2%
  - Post-international-break: mid-fav win drops -5.3pp, anti-blowout 73.4%, extreme goals +2.7pp
  - Underdog SoT-better vs Fav SoT-dominant: anti-blowout 72.5% vs 67.8% (+4.7pp)
  - Home mid-fav vs Away mid-fav: anti-blowout 70.4% vs 66.2% (+4.2pp)
  - Note: rest_diff is intentionally EXCLUDED as a naive fade due to UCL-elite selection bias.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from beidan.common.types import MatchProbabilityAnalysis

LEAGUE_DISPLAY: Dict[str, str] = {
    "E0": "英超",
    "D1": "德甲",
    "I1": "意甲",
    "SP1": "西甲",
    "F1": "法甲",
    "OTHER": "其他联赛",
}


@dataclass(frozen=True)
class MatchFeatureContext:
    """Pre-match structural feature context for a single match."""

    league_code: str = "OTHER"  # One of E0, D1, I1, SP1, F1, OTHER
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
    tier: str  # "strong_anchor" | "anti_blowout_zone" | "balanced_chaos"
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

    # Compute P(>=3 goals) from derived_total_goals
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
        reasons.append(f"低进球预期(≥3球{p_over25:.1%}<50%，抗穿盘顺风+2.0)")
    elif p_over25 >= 0.58:
        score -= 2.0
        reasons.append(f"高进球预期(≥3球{p_over25:.1%}≥58%，穿盘风险-2.0)")
    else:
        reasons.append(f"中性进球预期(≥3球{p_over25:.1%})")

    # 2. League structural gene (+5.9pp SP1/I1 vs D1)
    if lg in ("SP1", "I1"):
        score += 1.5
        reasons.append(f"{LEAGUE_DISPLAY[lg]}高抗穿盘/高卡一球基因(+1.5)")
    elif lg == "D1":
        score -= 1.5
        reasons.append("德甲高穿盘/高肥尾基因(-1.5)")
    elif lg in ("E0", "F1"):
        reasons.append(f"{LEAGUE_DISPLAY[lg]}中性联赛结构(0.0)")

    # 3. Post-international-break window (mid-fav win -5.3pp, fat-tail +2.7pp)
    if ctx.is_post_intl_break:
        if 0.50 <= fav_prob < 0.65:
            score += 1.5
            reasons.append("国际赛后首轮中强队掉速窗口(+1.5)")
        else:
            reasons.append("国际赛后首轮(进球方差放大，肥尾预警)")

    # 4. Recent 5-match SoT dominance (Proxy-xG, +4.7pp controlled gap)
    if ctx.fav_sot_diff_5_advantage is not None:
        if ctx.fav_sot_diff_5_advantage <= -1.0:
            score += 1.0
            reasons.append(f"弱队近5场射正反超({ctx.fav_sot_diff_5_advantage:+.1f}/场，抗穿盘+1.0)")
        elif ctx.fav_sot_diff_5_advantage >= 1.5:
            score -= 0.5
            reasons.append(f"强队近5场射正碾压({ctx.fav_sot_diff_5_advantage:+.1f}/场，防穿盘-0.5)")

    # 5. Venue structural adjustment inside mid-tier favorites (+4.2pp Home vs Away)
    if 0.50 <= fav_prob < 0.65:
        if fav_side == "home":
            score += 0.5
            reasons.append("主场中强队结构更稳(+0.5)")
        else:
            score -= 0.5
            reasons.append("客场中强队易现豪门打穿(-0.5)")

    # Fat-tail pruning rule for Total Goals / Exact Score
    prune_totals = bool(ctx.is_post_intl_break or (lg == "D1" and p_over25 >= 0.58))
    if prune_totals:
        reasons.append("触发肥尾剪枝：剔除总球Top2与精确比分")

    # Confidence tier & actionable verdict
    if fav_prob >= 0.65:
        tier = "strong_anchor"
        tier_label = "正路强胆区 (≥65%)"
        verdict = "优先正路胜/穿盘胆材（穿盘率近半，不建议抗穿盘）"
    elif fav_prob >= 0.50:
        tier = "anti_blowout_zone"
        tier_label = "抗穿盘猎区 (50%~65%)"
        if score >= 1.5:
            verdict = "首选抗穿盘（结构顺风，适合作为抗卡一球主力）"
        elif score >= -1.0:
            verdict = "中性抗穿盘（可作备选，优先同档更高结构分场次）"
        elif p_anti_blowout >= 0.68:
            verdict = "基础概率厚但结构逆风（德甲/高大球，仅轻仓抗穿盘）"
        else:
            verdict = "穿盘高危（结构逆风，降级或放弃抗穿盘）"
    else:
        tier = "balanced_chaos"
        tier_label = "焦灼混沌区 (<50%)"
        verdict = "盘面接近五五开（不强猜1X2胜负，观望或仅看赔率错价）"

    # Composite tie-breaker index: 1 structural point ~= 1.5pp tie-breaking adjustment
    # Keeps base probability dominant across wide gaps while breaking ties inside ~3-5pp bands.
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
        "anti_blowouts": anti_blowouts,
        "balanced": balanced,
        "all": anchors + anti_blowouts + balanced,
    }


def format_module6_summary(ranked: Dict[str, List[DecisionOverlayResult]]) -> str:
    """Render standardized Markdown for Module 6 (Feature-Driven Summary & Tie-Breaker)."""
    lines: List[str] = [
        "### 模块 6：特征驱动的综合研判与决策排序（Decision Tie-Breaker）",
        "",
        "| 优先级 / 分区 | 场次 | 联赛 | 强队胜率 | 模型抗穿盘率 | 结构特征分 | 肥尾剪枝 | 综合定调 |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for group_key, prefix in [
        ("anchors", "正路胆"),
        ("anti_blowouts", "抗穿盘"),
        ("balanced", "观望区"),
    ]:
        for idx, r in enumerate(ranked.get(group_key, []), start=1):
            prune_tag = "⚠️ 剔除总球/比分" if r.prune_totals_and_scores else "正常"
            lines.append(
                f"| {prefix} #{idx} | **{r.match_name}** | {LEAGUE_DISPLAY[r.league_code]} "
                f"| {r.fav_prob:.1%} | {r.model_anti_blowout_prob:.1%} "
                f"| `{r.anti_blowout_score:+.1f}` | {prune_tag} | {r.direction_verdict} |"
            )

    lines.append("")
    lines.append("**特征依据拆解**：")
    for r in ranked.get("all", []):
        reason_str = "；".join(r.feature_reasons)
        lines.append(f"- **{r.match_name}**：{reason_str}。")
    return "\n".join(lines)
