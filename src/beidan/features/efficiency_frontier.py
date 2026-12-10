"""Cross-League European Market Efficiency Frontier Study (v1.3).

Extends the framework from Tier-1 Top-5 Leagues (N=11,597) across 10 secondary European
leagues (E1, E2, D2, SP2, I2, F2, N1, P1, B1, T1; N=24,319) to 35,916 matches
(107,748 outcomes) over 7 consecutive seasons (19/20-25/26, 0 paid API credits).

Tests four market-microstructure hypotheses (enforcing one_bet_per_match=True):
  H1. Liquidity Ladder: Pinnacle closing overround & opening-to-closing volatility across 15 leagues.
  H2. Out-of-Domain De-Vig Generalization: 5-method closing calibration on 72,957 unseen Tier-2 outcomes.
  H3. Cross-Tier MarketMax Upper Bound & Ex-Post Closing AHCh Stratification (descriptive only; see v1.4 for clustered SEs & single-book checks).
  H4. Out-of-Domain Structural Separation: Low-total (<50% O2.5) anti-blowout spread across all 15 leagues.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from beidan.features.clv_audit import (
    CLV_SEASONS,
    ERA_A_SEASONS,
    ERA_B_SEASONS,
    MAX_AH_ODDS,
    MAX_TWO_WAY_RATIO_VS_PIN,
    StatSummary,
    audit_upstream_glitches,
    eval_1x2_rule,
    eval_ah_rule,
    eval_ou25_rule,
    settle_asian_handicap,
)
from beidan.features.devig_benchmark import DEVIG_METHODS, compute_calibration_metrics
from beidan.features.loader import (
    ALL_15_LEAGUES,
    default_cache_dir,
    download_all_seasons,
    league_tier,
)
from beidan.match_analysis.devig import devig_odds, devig_power, devig_shin


def load_15league_dataset(
    seasons: Sequence[str] = CLV_SEASONS,
    leagues: Sequence[str] = tuple(ALL_15_LEAGUES.keys()),
    cache_dir: Optional[Path] = None,
    auto_download: bool = True,
) -> pd.DataFrame:
    """Load all 15 European leagues with Power-Law 1X2 fair probs and 2-way AH/OU fair probs."""
    root = cache_dir or default_cache_dir()
    if auto_download:
        download_all_seasons(seasons=seasons, leagues=leagues, cache_dir=root)

    req_cols = [
        "PSH", "PSD", "PSA", "PSCH", "PSCD", "PSCA",
        "B365H", "B365D", "B365A", "MaxH", "MaxD", "MaxA", "AvgH", "AvgD", "AvgA",
        "P>2.5", "P<2.5", "PC>2.5", "PC<2.5",
        "B365>2.5", "B365<2.5", "Max>2.5", "Max<2.5",
        "AHh", "AHCh", "PAHH", "PAHA", "PCAHH", "PCAHA",
        "B365AHH", "B365AHA", "MaxAHH", "MaxAHA",
    ]

    frames: List[pd.DataFrame] = []
    for season in seasons:
        for lg in leagues:
            path = root / season / f"{lg}.csv"
            if not path.exists():
                continue
            raw = pd.read_csv(path, encoding="utf-8-sig", on_bad_lines="skip")
            if not {"HomeTeam", "AwayTeam", "FTHG", "FTAG", "Date"}.issubset(raw.columns):
                continue
            raw = raw.dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG", "Date"])
            cols_dict: Dict[str, object] = {
                "season": season,
                "league": lg,
                "tier": league_tier(lg),
                "HomeTeam": raw["HomeTeam"].values,
                "AwayTeam": raw["AwayTeam"].values,
                "FTHG": pd.to_numeric(raw["FTHG"], errors="coerce").values,
                "FTAG": pd.to_numeric(raw["FTAG"], errors="coerce").values,
            }
            for col in req_cols:
                if col in raw.columns:
                    cols_dict[col] = pd.to_numeric(raw[col], errors="coerce").values
                else:
                    cols_dict[col] = np.full(len(raw), np.nan)
            frames.append(pd.DataFrame(cols_dict))

    if not frames:
        raise RuntimeError("No historical 15-league CSVs could be loaded.")

    out = pd.concat(frames, ignore_index=True)
    out = out.dropna(subset=["FTHG", "FTAG", "PSH", "PSD", "PSA", "PSCH", "PSCD", "PSCA"]).copy()
    valid = (
        (out["PSH"] > 1.01) & (out["PSD"] > 1.01) & (out["PSA"] > 1.01)
        & (out["PSCH"] > 1.01) & (out["PSCD"] > 1.01) & (out["PSCA"] > 1.01)
    )
    out = out.loc[valid].reset_index(drop=True)
    out["hg"] = out["FTHG"].astype(int)
    out["ag"] = out["FTAG"].astype(int)
    out["y_1x2"] = np.where(out["hg"] > out["ag"], 0, np.where(out["hg"] == out["ag"], 1, 2))
    out["pin_open_ov"] = (1.0 / out["PSH"] + 1.0 / out["PSD"] + 1.0 / out["PSA"]) - 1.0
    out["pin_close_ov"] = (1.0 / out["PSCH"] + 1.0 / out["PSCD"] + 1.0 / out["PSCA"]) - 1.0

    n = len(out)
    po_h, po_d, po_a = np.zeros(n), np.zeros(n), np.zeros(n)
    pc_h, pc_d, pc_a = np.zeros(n), np.zeros(n), np.zeros(n)
    po_o25, po_u25 = np.full(n, np.nan), np.full(n, np.nan)
    pc_o25, pc_u25 = np.full(n, np.nan), np.full(n, np.nan)
    po_ahh, po_aha = np.full(n, np.nan), np.full(n, np.nan)
    pc_ahh, pc_aha = np.full(n, np.nan), np.full(n, np.nan)

    a_o = out[["PSH", "PSD", "PSA"]].to_numpy(dtype=float)
    a_c = out[["PSCH", "PSCD", "PSCA"]].to_numpy(dtype=float)
    a_po25 = out["P>2.5"].to_numpy(dtype=float)
    a_pu25 = out["P<2.5"].to_numpy(dtype=float)
    a_co25 = out["PC>2.5"].to_numpy(dtype=float)
    a_cu25 = out["PC<2.5"].to_numpy(dtype=float)
    a_pahh = out["PAHH"].to_numpy(dtype=float)
    a_paha = out["PAHA"].to_numpy(dtype=float)
    a_cahh = out["PCAHH"].to_numpy(dtype=float)
    a_caha = out["PCAHA"].to_numpy(dtype=float)

    for i in range(n):
        qo = devig_power(a_o[i])
        qc = devig_power(a_c[i])
        po_h[i], po_d[i], po_a[i] = qo[0], qo[1], qo[2]
        pc_h[i], pc_d[i], pc_a[i] = qc[0], qc[1], qc[2]

        if np.isfinite(a_po25[i]) and np.isfinite(a_pu25[i]) and a_po25[i] > 1.01 and a_pu25[i] > 1.01:
            q = devig_shin([a_po25[i], a_pu25[i]])
            po_o25[i], po_u25[i] = q[0], q[1]
        if np.isfinite(a_co25[i]) and np.isfinite(a_cu25[i]) and a_co25[i] > 1.01 and a_cu25[i] > 1.01:
            q = devig_shin([a_co25[i], a_cu25[i]])
            pc_o25[i], pc_u25[i] = q[0], q[1]
        if np.isfinite(a_pahh[i]) and np.isfinite(a_paha[i]) and a_pahh[i] > 1.01 and a_paha[i] > 1.01:
            q = devig_shin([a_pahh[i], a_paha[i]])
            po_ahh[i], po_aha[i] = q[0], q[1]
        if np.isfinite(a_cahh[i]) and np.isfinite(a_caha[i]) and a_cahh[i] > 1.01 and a_caha[i] > 1.01:
            q = devig_shin([a_cahh[i], a_caha[i]])
            pc_ahh[i], pc_aha[i] = q[0], q[1]

    out["po_h"], out["po_d"], out["po_a"] = po_h, po_d, po_a
    out["pc_h"], out["pc_d"], out["pc_a"] = pc_h, pc_d, pc_a
    out["po_o25"], out["po_u25"] = po_o25, po_u25
    out["pc_o25"], out["pc_u25"] = pc_o25, pc_u25
    out["po_ahh"], out["po_aha"] = po_ahh, po_aha
    out["pc_ahh"], out["pc_aha"] = pc_ahh, pc_aha
    out["fav_is_h"] = (out["po_h"] >= out["po_a"]).astype(int)
    out["fav_prob"] = np.maximum(out["po_h"], out["po_a"])
    out["fav_gd"] = np.where(out["fav_is_h"] == 1, out["hg"] - out["ag"], out["ag"] - out["hg"])
    out["anti_blowout"] = (out["fav_gd"] <= 1).astype(int)
    out["move_tv"] = 0.5 * (np.abs(pc_h - po_h) + np.abs(pc_d - po_d) + np.abs(pc_a - po_a))
    return out


def decompose_ah_steam_moves(
    df: pd.DataFrame,
    ev_threshold: float = 1.02,
    max_ratio_vs_pin: float = MAX_TWO_WAY_RATIO_VS_PIN,
    one_bet_per_match: bool = True,
) -> Dict[str, object]:
    """Ex-post descriptive stratification of CleanMax AH EV>=threshold bets by realized closing line shift.

    Note: Stratifying by realized AHCh is a post-treatment descriptive decomposition (not an
    ex-ante selection rule). The ex-ante observable statistic is `favorable_move_share`.
    """
    sub = df.dropna(subset=["AHh", "AHCh", "PAHH", "PAHA", "po_ahh", "po_aha", "MaxAHH", "MaxAHA"])
    same_pnl: List[float] = []
    fav_steam_pnl: List[float] = []
    adv_move_pnl: List[float] = []
    same_clv: List[float] = []

    hg = sub["hg"].to_numpy(dtype=int)
    ag = sub["ag"].to_numpy(dtype=int)
    ahh = sub["AHh"].to_numpy(dtype=float)
    ahch = sub["AHCh"].to_numpy(dtype=float)
    pahh = sub["PAHH"].to_numpy(dtype=float)
    paha = sub["PAHA"].to_numpy(dtype=float)
    po_h = sub["po_ahh"].to_numpy(dtype=float)
    po_a = sub["po_aha"].to_numpy(dtype=float)
    pc_h = sub["pc_ahh"].to_numpy(dtype=float)
    pc_a = sub["pc_aha"].to_numpy(dtype=float)
    mh = sub["MaxAHH"].to_numpy(dtype=float)
    ma = sub["MaxAHA"].to_numpy(dtype=float)

    for i in range(len(sub)):
        candidates = []
        for side, (o, ref, p_o, p_c) in enumerate(
            ((mh[i], pahh[i], po_h[i], pc_h[i]), (ma[i], paha[i], po_a[i], pc_a[i]))
        ):
            if not np.isfinite(o) or o <= 1.01 or o > MAX_AH_ODDS or ref <= 1.01 or (o / ref) > max_ratio_vs_pin:
                continue
            ev_open = o * p_o
            if ev_open >= ev_threshold:
                candidates.append((float(ev_open), side, float(o), float(p_c)))
        if not candidates:
            continue
        selected = [max(candidates, key=lambda x: x[0])] if one_bet_per_match else candidates
        for _, side, o, p_c in selected:
            gd = (hg[i] - ag[i]) if side == 0 else (ag[i] - hg[i])
            line = ahh[i] if side == 0 else -ahh[i]
            c_line = ahch[i] if side == 0 else -ahch[i]
            pnl = settle_asian_handicap(int(gd), float(line), float(o))
            if abs(c_line - line) < 1e-6:
                same_pnl.append(pnl)
                if np.isfinite(p_c):
                    same_clv.append(o * p_c - 1.0)
            elif c_line < line:
                fav_steam_pnl.append(pnl)
            else:
                adv_move_pnl.append(pnl)

    moved_total = len(fav_steam_pnl) + len(adv_move_pnl)
    return {
        "methodology_note": "Ex-post descriptive stratification conditioned on realized AHCh (not an ex-ante trading filter).",
        "same_line": StatSummary.from_array(same_pnl).to_dict(),
        "same_line_clv": StatSummary.from_array(same_clv).to_dict(),
        "favorable_steam_move": StatSummary.from_array(fav_steam_pnl).to_dict(),
        "adverse_line_move": StatSummary.from_array(adv_move_pnl).to_dict(),
        "favorable_move_share": round(len(fav_steam_pnl) / moved_total, 4) if moved_total > 0 else 0.0,
    }


def run_efficiency_frontier_study(df: Optional[pd.DataFrame] = None) -> Dict[str, object]:
    """Run all 4 v1.3 cross-league efficiency frontier hypotheses across 15 European leagues."""
    data = df if df is not None else load_15league_dataset()
    t1_mask = data["tier"] == "Tier1_Top5"
    t2_mask = ~t1_mask

    # H1: Per-league efficiency frontier table
    league_rows: List[Dict[str, object]] = []
    for lg, name in ALL_15_LEAGUES.items():
        sub = data[data["league"] == lg]
        if len(sub) == 0:
            continue
        r1 = eval_1x2_rule(sub, ("MaxH", "MaxD", "MaxA"), 1.00, odds_band=(1.01, 2.0))
        ah2 = eval_ah_rule(sub, ("MaxAHH", "MaxAHA"), 1.02, False, apply_sanity_guard=True)
        ou0 = eval_ou25_rule(sub, ("Max>2.5", "Max<2.5"), 1.00, apply_sanity_guard=True)
        league_rows.append(
            {
                "league": lg,
                "name": name,
                "tier": league_tier(lg),
                "n_matches": len(sub),
                "pin_close_vig_pct": round(float(sub["pin_close_ov"].mean() * 100.0), 3),
                "move_tv_pp": round(float(sub["move_tv"].mean() * 100.0), 3),
                "max1x2_under2_freq_pct": round(r1["n"] / len(sub) * 100.0, 2),
                "max1x2_under2": r1,
                "cleanmax_ah_102_freq_pct": round(ah2["n"] / len(sub) * 100.0, 2),
                "cleanmax_ah_102": ah2,
                "cleanmax_ou25_100": ou0,
            }
        )
    league_rows.sort(key=lambda x: x["pin_close_vig_pct"])

    # H2: Out-of-domain 5-method de-vigging calibration on all Tier-2 outcomes
    t2_df = data[t2_mask]
    y2 = t2_df["y_1x2"].to_numpy(dtype=int)
    c2 = t2_df[["PSCH", "PSCD", "PSCA"]].to_numpy(dtype=float)
    ood_devig: Dict[str, object] = {}
    for method in DEVIG_METHODS:
        p_close = np.vstack([devig_odds(row, method=method) for row in c2])
        ood_devig[method] = compute_calibration_metrics(p_close, y2)

    # H3: Tier summary, All-15 pooled totals, Cross-Era Tier-2 stability & AH steam decomposition
    tier_summary: Dict[str, object] = {}
    for label, mask in (
        ("Tier1_Top5", t1_mask),
        ("Tier2_TopDiv", data["tier"] == "Tier2_TopDiv"),
        ("Tier2_Div2", data["tier"] == "Tier2_Div2"),
        ("All_Tier2", t2_mask),
        ("All_15_Leagues", pd.Series(True, index=data.index)),
    ):
        sub = data[mask]
        tier_summary[label] = {
            "n_matches": len(sub),
            "pin_close_vig_pct": round(float(sub["pin_close_ov"].mean() * 100.0), 3),
            "move_tv_pp": round(float(sub["move_tv"].mean() * 100.0), 3),
            "power_max1x2_under2": eval_1x2_rule(sub, ("MaxH", "MaxD", "MaxA"), 1.00, odds_band=(1.01, 2.0)),
            "cleanmax_ah_102": eval_ah_rule(sub, ("MaxAHH", "MaxAHA"), 1.02, False, apply_sanity_guard=True),
            "cleanmax_ou25_100": eval_ou25_rule(sub, ("Max>2.5", "Max<2.5"), 1.00, apply_sanity_guard=True),
            "cleanmax_ou25_102": eval_ou25_rule(sub, ("Max>2.5", "Max<2.5"), 1.02, apply_sanity_guard=True),
        }

    tier2_cross_era: Dict[str, object] = {}
    for era_lbl, seasons_list in (("EraA_1920_2122", ERA_A_SEASONS), ("EraB_2223_2526", ERA_B_SEASONS)):
        sub = t2_df[t2_df["season"].isin(seasons_list)]
        tier2_cross_era[era_lbl] = {
            "n_matches": len(sub),
            "power_max1x2_under2": eval_1x2_rule(sub, ("MaxH", "MaxD", "MaxA"), 1.00, odds_band=(1.01, 2.0)),
            "cleanmax_ah_102": eval_ah_rule(sub, ("MaxAHH", "MaxAHA"), 1.02, False, apply_sanity_guard=True),
            "cleanmax_ou25_100": eval_ou25_rule(sub, ("Max>2.5", "Max<2.5"), 1.00, apply_sanity_guard=True),
        }

    # H4: Universal Low-Total Anti-Blowout Structural Spread in [52%, 62%]
    h4_structural: Dict[str, object] = {}
    for label, mask in (
        ("Tier1_Top5", t1_mask),
        ("All_Tier2", t2_mask),
        ("All_15_Leagues", pd.Series(True, index=data.index)),
    ):
        sub = data[mask & (data["fav_prob"] >= 0.52) & (data["fav_prob"] <= 0.62) & data["po_o25"].notna()]
        lo = sub[sub["po_o25"] < 0.50]
        hi = sub[sub["po_o25"] >= 0.58]
        lo_rate = float(lo["anti_blowout"].mean()) if len(lo) else 0.0
        hi_rate = float(hi["anti_blowout"].mean()) if len(hi) else 0.0
        h4_structural[label] = {
            "low_total_n": len(lo),
            "low_total_anti_rate": round(lo_rate, 4),
            "high_total_n": len(hi),
            "high_total_anti_rate": round(hi_rate, 4),
            "spread_pp": round((lo_rate - hi_rate) * 100.0, 2),
        }

    return {
        "n_matches": len(data),
        "n_outcomes": len(data) * 3,
        "seasons": list(CLV_SEASONS),
        "n_leagues": len(league_rows),
        "data_hygiene_audit": {
            "tier1": audit_upstream_glitches(data[t1_mask]),
            "tier2": audit_upstream_glitches(t2_df),
        },
        "h1_league_frontier": league_rows,
        "h2_tier2_ood_devig": ood_devig,
        "h3_tier_summary": tier_summary,
        "h3_tier2_cross_era": tier2_cross_era,
        "h3_tier2_ah_steam_decomposition": decompose_ah_steam_moves(t2_df, ev_threshold=1.02),
        "h4_universal_low_total_spread": h4_structural,
    }
