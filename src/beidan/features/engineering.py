"""Strict anti-leakage chronological feature engineering for Top-5 European Leagues.

All rolling and schedule features are computed strictly from matches occurring
BEFORE the target match's date so there is zero future data leakage.
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Deque, Dict, List, Tuple

import numpy as np
import pandas as pd

from beidan.features.loader import LEAGUES
from beidan.match_analysis.devig import devig_shin

# Feature group registries for clean ablation studies.
GROUP1_SCHEDULE: List[str] = [
    "is_post_intl_break",
    "home_rest_days",
    "away_rest_days",
    "rest_diff",
    "home_congested",
    "away_congested",
]

GROUP2_LEAGUE_MARKET: List[str] = [
    "is_E0",
    "is_D1",
    "is_I1",
    "is_SP1",
    "is_F1",
    "league_draw_rate",
    "league_over25_rate",
    "league_blowout_rate",
    "league_one_goal_rate",
    "fav_prob",
    "is_away_fav",
    "is_mid_away_fav",
    "is_strong_fav",
    "p_pin_over25",
]

GROUP3_FORM_BUBBLE: List[str] = [
    "sot_diff_5_diff",
    "gd_diff_5_diff",
    "pts_rate_5_diff",
    "win_streak_h",
    "win_streak_a",
    "win_streak_diff",
    "form_luck_residual_h",
    "form_luck_residual_a",
    "form_luck_residual_diff",
    "venue_sot_diff_5_diff",
]

ALL_FEATURE_COLS: List[str] = GROUP1_SCHEDULE + GROUP2_LEAGUE_MARKET + GROUP3_FORM_BUBBLE


def _safe_mean(vals: List[float], default: float = 0.0) -> float:
    return float(np.mean(vals)) if vals else default


def _compute_sot_share(history: Deque[Tuple[float, float, float, float]]) -> float:
    """Compute Proxy-xG dominance share from rolling (gf, ga, sot_f, sot_a) tuples."""
    if not history:
        return 0.5
    sot_f = sum(x[2] for x in history)
    sot_a = sum(x[3] for x in history)
    denom = sot_f + sot_a
    if denom <= 0.0:
        return 0.5
    return float(sot_f / denom)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build all 3 feature groups strictly chronologically (zero leakage)."""
    data = df.sort_values(["date", "league", "home_team"]).reset_index(drop=True).copy()

    # 1. Compute Pinnacle Shin baseline probabilities (pre-match known)
    p_h = np.zeros(len(data), dtype=float)
    p_d = np.zeros(len(data), dtype=float)
    p_a = np.zeros(len(data), dtype=float)
    p_o25 = np.full(len(data), np.nan, dtype=float)

    for idx, row in enumerate(data.itertuples(index=False)):
        probs = devig_shin([row.pin_h, row.pin_d, row.pin_a])
        p_h[idx], p_d[idx], p_a[idx] = probs[0], probs[1], probs[2]
        if pd.notna(row.pin_over25) and pd.notna(row.pin_under25) and row.pin_over25 > 1.01 and row.pin_under25 > 1.01:
            ou_probs = devig_shin([row.pin_over25, row.pin_under25])
            p_o25[idx] = ou_probs[0]

    data["p_pin_h"] = p_h
    data["p_pin_d"] = p_d
    data["p_pin_a"] = p_a
    # Fill rare missing O/U 2.5 with league-neutral 0.50 for feature completeness (track mask separately)
    data["has_pin_over25"] = ~np.isnan(p_o25)
    data["p_pin_over25"] = np.where(np.isnan(p_o25), 0.52, p_o25)

    # Targets
    data["y_1x2"] = np.where(data["hg"] > data["ag"], 0, np.where(data["hg"] == data["ag"], 1, 2))
    data["total_goals"] = data["hg"] + data["ag"]
    data["y_over25"] = (data["total_goals"] >= 3).astype(int)
    data["fav_is_home"] = (data["p_pin_h"] >= data["p_pin_a"]).astype(int)
    data["fav_margin"] = np.where(
        data["fav_is_home"] == 1,
        data["hg"] - data["ag"],
        data["ag"] - data["hg"],
    )
    data["y_fav_blowout"] = (data["fav_margin"] >= 2).astype(int)
    data["y_fav_one_goal"] = (data["fav_margin"] == 1).astype(int)
    data["y_underdog_unbeaten"] = (data["fav_margin"] <= 0).astype(int)

    # 2. Strict chronological state trackers (updated AFTER each matchday)
    # Team overall rolling window (last 5): (gf, ga, sot_f, sot_a, pts)
    team_hist_5: Dict[Tuple[str, str], Deque[Tuple[float, float, float, float, float]]] = defaultdict(lambda: deque(maxlen=5))
    # Team venue-specific rolling window (last 5): (sot_f - sot_a)
    team_home_sot5: Dict[Tuple[str, str], Deque[float]] = defaultdict(lambda: deque(maxlen=5))
    team_away_sot5: Dict[Tuple[str, str], Deque[float]] = defaultdict(lambda: deque(maxlen=5))
    # Consecutive win streak & games played in current season
    team_win_streak: Dict[Tuple[str, str], int] = defaultdict(int)
    team_games_season: Dict[Tuple[str, str, str], int] = defaultdict(int)
    team_last_date: Dict[Tuple[str, str], pd.Timestamp] = {}

    # League rolling historical stats (anchored with weak Bayesian prior across seasons)
    league_stats: Dict[str, List[float]] = {
        lg: [20.0 * 0.26, 20.0 * 0.52, 20.0 * 0.36, 20.0 * 0.38, 20.0]
        for lg in LEAGUES
    }  # [draws, over25, blowouts, one_goal, count]
    league_last_matchday: Dict[Tuple[str, str], pd.Timestamp] = {}

    # Pre-allocate feature columns
    feat_rows: List[Dict[str, float]] = []

    # Process grouped by (date) so same-day matches never leak into each other
    for match_date, day_df in data.groupby("date", sort=True):
        day_updates = []
        # Pre-compute per-league gap since previous league matchday
        league_gaps: Dict[Tuple[str, str], float] = {}
        for (season, lg), _ in day_df.groupby(["season", "league"]):
            prev_dt = league_last_matchday.get((season, lg))
            league_gaps[(season, lg)] = float((match_date - prev_dt).days) if prev_dt is not None else 0.0

        for row in day_df.itertuples():
            season = row.season
            lg = row.league
            h_key = (lg, row.home_team)
            a_key = (lg, row.away_team)

            # Group 1: Schedule & Fatigue
            h_games = team_games_season[(season, lg, row.home_team)]
            a_games = team_games_season[(season, lg, row.away_team)]
            prev_h = team_last_date.get(h_key)
            prev_a = team_last_date.get(a_key)
            h_rest = float(np.clip((match_date - prev_h).days, 2, 21)) if (prev_h is not None and h_games > 0) else 7.0
            a_rest = float(np.clip((match_date - prev_a).days, 2, 21)) if (prev_a is not None and a_games > 0) else 7.0
            # International break: both teams played >=2 games this season and rest >= 12 days (or league gap >= 11 days)
            is_post_intl = 1.0 if (
                h_games >= 2 and a_games >= 2 and (h_rest >= 12.0 and a_rest >= 12.0) and league_gaps[(season, lg)] >= 10.0
            ) else 0.0

            # Group 2: League & Market Structure
            ls = league_stats[lg]
            lg_draw = ls[0] / ls[4]
            lg_o25 = ls[1] / ls[4]
            lg_blow = ls[2] / ls[4]
            lg_oneg = ls[3] / ls[4]
            fav_prob = max(row.p_pin_h, row.p_pin_a)
            is_away_fav = 1.0 if row.p_pin_a > row.p_pin_h else 0.0
            is_mid_away_fav = 1.0 if (is_away_fav == 1.0 and 0.50 <= fav_prob <= 0.63) else 0.0
            is_strong_fav = 1.0 if fav_prob >= 0.65 else 0.0

            # Group 3: Team Form & Win-Streak Bubble (Proxy-xG)
            hh = team_hist_5[h_key]
            ah = team_hist_5[a_key]
            h_sot_diff5 = _safe_mean([x[2] - x[3] for x in hh], 0.0)
            a_sot_diff5 = _safe_mean([x[2] - x[3] for x in ah], 0.0)
            h_gd5 = _safe_mean([x[0] - x[1] for x in hh], 0.0)
            a_gd5 = _safe_mean([x[0] - x[1] for x in ah], 0.0)
            h_pts5 = _safe_mean([x[4] / 3.0 for x in hh], 0.5)
            a_pts5 = _safe_mean([x[4] / 3.0 for x in ah], 0.5)
            h_sot_share5 = _compute_sot_share(deque((x[0], x[1], x[2], x[3]) for x in hh))
            a_sot_share5 = _compute_sot_share(deque((x[0], x[1], x[2], x[3]) for x in ah))

            h_luck = h_pts5 - h_sot_share5
            a_luck = a_pts5 - a_sot_share5
            h_streak = float(min(team_win_streak[h_key], 8))
            a_streak = float(min(team_win_streak[a_key], 8))
            h_venue_sot5 = _safe_mean(list(team_home_sot5[h_key]), 0.0)
            a_venue_sot5 = _safe_mean(list(team_away_sot5[a_key]), 0.0)

            feat_rows.append({
                "idx": row.Index,
                # Group 1
                "is_post_intl_break": is_post_intl,
                "home_rest_days": h_rest,
                "away_rest_days": a_rest,
                "rest_diff": h_rest - a_rest,
                "home_congested": 1.0 if h_rest <= 4.0 else 0.0,
                "away_congested": 1.0 if a_rest <= 4.0 else 0.0,
                # Group 2
                "is_E0": 1.0 if lg == "E0" else 0.0,
                "is_D1": 1.0 if lg == "D1" else 0.0,
                "is_I1": 1.0 if lg == "I1" else 0.0,
                "is_SP1": 1.0 if lg == "SP1" else 0.0,
                "is_F1": 1.0 if lg == "F1" else 0.0,
                "league_draw_rate": lg_draw,
                "league_over25_rate": lg_o25,
                "league_blowout_rate": lg_blow,
                "league_one_goal_rate": lg_oneg,
                "fav_prob": fav_prob,
                "is_away_fav": is_away_fav,
                "is_mid_away_fav": is_mid_away_fav,
                "is_strong_fav": is_strong_fav,
                # Group 3
                "sot_diff_5_diff": h_sot_diff5 - a_sot_diff5,
                "gd_diff_5_diff": h_gd5 - a_gd5,
                "pts_rate_5_diff": h_pts5 - a_pts5,
                "win_streak_h": h_streak,
                "win_streak_a": a_streak,
                "win_streak_diff": h_streak - a_streak,
                "form_luck_residual_h": h_luck,
                "form_luck_residual_a": a_luck,
                "form_luck_residual_diff": h_luck - a_luck,
                "venue_sot_diff_5_diff": h_venue_sot5 - a_venue_sot5,
                # Helper diagnostics (not necessarily in linear model)
                "fav_luck_residual": h_luck if row.p_pin_h >= row.p_pin_a else a_luck,
                "fav_win_streak": h_streak if row.p_pin_h >= row.p_pin_a else a_streak,
                "min_games_played": float(min(h_games, a_games)),
            })
            day_updates.append(row)

        # Post-matchday state updates (strictly AFTER recording features)
        for row in day_updates:
            season = row.season
            lg = row.league
            h_key = (lg, row.home_team)
            a_key = (lg, row.away_team)
            hst = float(row.hst) if pd.notna(row.hst) else float(row.hg) * 2.5
            ast = float(row.ast) if pd.notna(row.ast) else float(row.ag) * 2.5
            h_pts = 3.0 if row.hg > row.ag else (1.0 if row.hg == row.ag else 0.0)
            a_pts = 3.0 if row.ag > row.hg else (1.0 if row.hg == row.ag else 0.0)

            team_hist_5[h_key].append((float(row.hg), float(row.ag), hst, ast, h_pts))
            team_hist_5[a_key].append((float(row.ag), float(row.hg), ast, hst, a_pts))
            team_home_sot5[h_key].append(hst - ast)
            team_away_sot5[a_key].append(ast - hst)

            team_win_streak[h_key] = (team_win_streak[h_key] + 1) if h_pts == 3.0 else 0
            team_win_streak[a_key] = (team_win_streak[a_key] + 1) if a_pts == 3.0 else 0
            team_games_season[(season, lg, row.home_team)] += 1
            team_games_season[(season, lg, row.away_team)] += 1
            team_last_date[h_key] = match_date
            team_last_date[a_key] = match_date
            league_last_matchday[(season, lg)] = match_date

            ls = league_stats[lg]
            ls[0] += 1.0 if row.hg == row.ag else 0.0
            ls[1] += 1.0 if (row.hg + row.ag) >= 3 else 0.0
            ls[2] += 1.0 if abs(row.hg - row.ag) >= 2 else 0.0
            ls[3] += 1.0 if abs(row.hg - row.ag) == 1 else 0.0
            ls[4] += 1.0

    feat_df = pd.DataFrame(feat_rows).set_index("idx").sort_index()
    return pd.concat([data, feat_df], axis=1)
