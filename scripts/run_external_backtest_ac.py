#!/usr/bin/env python3
"""External Out-of-Sample Backtest A (10-Year Pre-Match Opening Lines) + C (2-Fold Parlay Risk/Bankroll Stress Test).

Strictly uses PRE-MATCH OPENING Pinnacle odds (PSH/PSD/PSA, P>2.5/P<2.5) with zero
closing-line leakage, and separately audits 2026/27 live season via AvgH/Avg>2.5.
Zero The Odds API credits consumed.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from beidan.features.loader import BASE_URL, LEAGUES, default_cache_dir
from beidan.match_analysis.devig import devig_shin

ERA1_SEASONS = ["1617", "1718", "1819", "1920", "2021"]  # Untouched 5 earlier seasons
ERA2_SEASONS = ["2122", "2223", "2324", "2425", "2526"]  # Existing 5 seasons
ERA3_SEASONS = ["2627"]  # Live current season (Avg opening odds)


def _download_seasons(seasons: Sequence[str], cache_dir: Path, refresh_live: bool = False) -> None:
    for season in seasons:
        sdir = cache_dir / season
        sdir.mkdir(parents=True, exist_ok=True)
        for lg in LEAGUES:
            dest = sdir / f"{lg}.csv"
            if dest.exists() and dest.stat().st_size > 100 and not (refresh_live and season == "2627"):
                continue
            url = BASE_URL.format(season=season, league=lg)
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            try:
                with urllib.request.urlopen(req, timeout=15) as resp:
                    dest.write_bytes(resp.read())
                time.sleep(0.04)
            except Exception as exc:
                print(f"WARN: failed {season}/{lg}: {exc}")


def _parse_dates(series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(series, format="%d/%m/%Y", errors="coerce")
    m = parsed.isna()
    if m.any():
        parsed.loc[m] = pd.to_datetime(series.loc[m], format="%d/%m/%y", errors="coerce")
    return parsed


def _load_opening_dataset(
    seasons: Sequence[str],
    use_avg_fallback: bool = False,
    cache_dir: Optional[Path] = None,
) -> pd.DataFrame:
    cdir = cache_dir if cache_dir is not None else default_cache_dir()
    _download_seasons(seasons, cdir)
    frames: List[pd.DataFrame] = []
    for season in seasons:
        for lg in LEAGUES:
            path = cdir / season / f"{lg}.csv"
            if not path.exists():
                continue
            df = pd.read_csv(path, encoding="utf-8-sig", on_bad_lines="skip")
            if "HomeTeam" not in df.columns or "FTHG" not in df.columns:
                continue
            df = df.dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG", "Date"]).copy()
            df["season"] = season
            df["league"] = lg
            df["date"] = _parse_dates(df["Date"])
            df = df.dropna(subset=["date"])

            # Strictly PRE-MATCH OPENING odds (PSH/PSD/PSA, P>2.5/P<2.5)
            # Also load closing (PSCH/PC>2.5) ONLY for opening-vs-closing comparison audit
            def _num(col: str) -> pd.Series:
                return pd.to_numeric(df[col], errors="coerce") if col in df.columns else pd.Series(np.nan, index=df.index)

            if use_avg_fallback:
                df["open_h"] = _num("PSH").combine_first(_num("AvgH"))
                df["open_d"] = _num("PSD").combine_first(_num("AvgD"))
                df["open_a"] = _num("PSA").combine_first(_num("AvgA"))
                df["open_o25"] = _num("P>2.5").combine_first(_num("Avg>2.5")).combine_first(_num("BbAv>2.5"))
                df["open_u25"] = _num("P<2.5").combine_first(_num("Avg<2.5")).combine_first(_num("BbAv<2.5"))
            else:
                df["open_h"] = _num("PSH")
                df["open_d"] = _num("PSD")
                df["open_a"] = _num("PSA")
                # Pre-19/20 CSVs sometimes named Pinnacle O/U or BbAv>2.5; strictly check P>2.5 first
                df["open_o25"] = _num("P>2.5")
                df["open_u25"] = _num("P<2.5")

            df["close_h"] = _num("PSCH")
            df["close_d"] = _num("PSCD")
            df["close_a"] = _num("PSCA")
            df["close_o25"] = _num("PC>2.5")
            df["close_u25"] = _num("PC<2.5")
            df["FTHG"] = _num("FTHG")
            df["FTAG"] = _num("FTAG")
            df = df.dropna(subset=["FTHG", "FTAG"])

            keep = [
                "season", "league", "date", "HomeTeam", "AwayTeam", "FTHG", "FTAG",
                "open_h", "open_d", "open_a", "open_o25", "open_u25",
                "close_h", "close_d", "close_a", "close_o25", "close_u25",
            ]
            frames.append(df[keep])

    out = pd.concat(frames, ignore_index=True)
    out["hg"] = out["FTHG"].astype(int)
    out["ag"] = out["FTAG"].astype(int)
    valid = (out["open_h"] > 1.01) & (out["open_d"] > 1.01) & (out["open_a"] > 1.01)
    out = out.loc[valid].sort_values(["date", "league", "HomeTeam"]).reset_index(drop=True)

    # Compute Shin fair probabilities strictly from OPENING odds
    p_h = np.zeros(len(out))
    p_d = np.zeros(len(out))
    p_a = np.zeros(len(out))
    p_o25 = np.full(len(out), np.nan)
    c_fav = np.full(len(out), np.nan)

    for i, r in enumerate(out.itertuples(index=False)):
        q = devig_shin([r.open_h, r.open_d, r.open_a])
        p_h[i], p_d[i], p_a[i] = q[0], q[1], q[2]
        if pd.notna(r.open_o25) and pd.notna(r.open_u25) and r.open_o25 > 1.01 and r.open_u25 > 1.01:
            p_o25[i] = devig_shin([r.open_o25, r.open_u25])[0]
        if pd.notna(r.close_h) and pd.notna(r.close_d) and pd.notna(r.close_a) and r.close_h > 1.01 and r.close_d > 1.01 and r.close_a > 1.01:
            cq = devig_shin([r.close_h, r.close_d, r.close_a])
            c_fav[i] = max(cq[0], cq[2])

    out["p_h"] = p_h
    out["p_d"] = p_d
    out["p_a"] = p_a
    out["p_o25"] = p_o25
    out["has_o25"] = ~np.isnan(p_o25)
    out["fav_is_h"] = (out["p_h"] >= out["p_a"]).astype(int)
    out["fav_prob"] = np.maximum(out["p_h"], out["p_a"])
    out["fav_open_odds"] = np.where(out["fav_is_h"] == 1, out["open_h"], out["open_a"])
    out["close_fav_prob"] = c_fav
    out["fav_margin"] = np.where(out["fav_is_h"] == 1, out["hg"] - out["ag"], out["ag"] - out["hg"])
    out["total_goals"] = out["hg"] + out["ag"]
    return out


def _poisson_anti_blowout_prob(fav_p: float, p_o25: float) -> Tuple[float, float]:
    """Fast calibrated bivariate-independent Poisson approximation for P(fav_margin <= 1) and P(underdog_unbeaten).

    Used ONLY to estimate fair pre-match anti-blowout odds when exact alternate -1.5 lines aren't in CSV.
    """
    # Estimate total lambda from p_o25 = 1 - exp(-L)*(1 + L + L^2/2)
    lo, hi = 0.5, 6.0
    for _ in range(25):
        mid = 0.5 * (lo + hi)
        po = 1.0 - math.exp(-mid) * (1.0 + mid + 0.5 * mid * mid)
        if po < p_o25:
            lo = mid
        else:
            hi = mid
    lam_tot = 0.5 * (lo + hi)

    # Solve split s in (0.5, 0.95) so Poisson P(X > Y) matches fav_p
    slo, shi = 0.50, 0.95
    ks = np.arange(11)
    facts = np.array([math.factorial(int(k)) for k in ks], dtype=float)

    def _grid(s: float) -> np.ndarray:
        lf = lam_tot * s
        lu = lam_tot * (1.0 - s)
        pf = np.exp(-lf) * np.power(lf, ks) / facts
        pu = np.exp(-lu) * np.power(lu, ks) / facts
        return np.outer(pf, pu)

    for _ in range(22):
        sm = 0.5 * (slo + shi)
        g = _grid(sm)
        pw = float(np.sum(np.tril(g, k=-1)))  # X > Y (rows > cols)
        if pw < fav_p:
            slo = sm
        else:
            shi = sm
    g = _grid(0.5 * (slo + shi))
    p_blow = float(np.sum(np.tril(g, k=-2)))  # X - Y >= 2
    p_anti = max(0.05, min(0.95, 1.0 - p_blow))
    p_unb = max(0.05, min(0.95, 1.0 - fav_p))
    return p_anti, p_unb


def _run_parlay_simulation(
    legs: List[Tuple[pd.Timestamp, str, bool, float]],
    name: str,
    vig_factor: float,
    label_vig: str,
) -> Dict[str, object]:
    """Pair legs sequentially within a 3-day matchday window into 2-fold parlays (1 unit flat stake)."""
    legs_sorted = sorted(legs, key=lambda x: x[0])
    parlays = []
    i = 0
    while i + 1 < len(legs_sorted):
        d1, m1, h1, fair_o1 = legs_sorted[i]
        d2, m2, h2, fair_o2 = legs_sorted[i + 1]
        if (d2 - d1).days <= 3 and m1 != m2:
            o1 = max(1.02, fair_o1 * vig_factor)
            o2 = max(1.02, fair_o2 * vig_factor)
            win = h1 and h2
            ret = (o1 * o2) if win else 0.0
            parlays.append((win, o1 * o2, ret))
            i += 2
        else:
            i += 1

    if not parlays:
        return {"name": name, "vig": label_vig, "n": 0}

    n = len(parlays)
    wins = sum(1 for w, _, _ in parlays if w)
    avg_win_odds = float(np.mean([o for w, o, _ in parlays if w])) if wins else 0.0
    pnl = np.array([r - 1.0 for _, _, r in parlays], dtype=float)
    cum = np.cumsum(pnl)
    peak = np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
    dd = peak - cum
    max_dd = float(np.max(dd)) if len(dd) else 0.0

    # Max consecutive losing streak
    max_lose = cur = 0
    for w, _, _ in parlays:
        if not w:
            cur += 1
            max_lose = max(max_lose, cur)
        else:
            cur = 0

    roi = float(np.sum(pnl) / n)
    return {
        "name": name,
        "vig": label_vig,
        "n_parlays": n,
        "win_rate": round(wins / n, 4),
        "avg_win_mult": round(avg_win_odds, 3),
        "roi": round(roi, 4),
        "max_lose_streak": max_lose,
        "max_drawdown_units": round(max_dd, 2),
    }


def _run_mixed_parlay_simulation(
    pool_a: List[Tuple[pd.Timestamp, str, bool, float]],
    pool_b: List[Tuple[pd.Timestamp, str, bool, float]],
    name: str,
    vig_a: float,
    vig_b: float,
    label_vig: str,
) -> Dict[str, object]:
    """Pair 1 leg from pool_a with 1 leg from pool_b within a 3-day window (2-fold #1 + #2)."""
    a_s = sorted(pool_a, key=lambda x: x[0])
    b_s = sorted(pool_b, key=lambda x: x[0])
    used_b = set()
    parlays = []
    for d1, m1, h1, fo1 in a_s:
        for idx, (d2, m2, h2, fo2) in enumerate(b_s):
            if idx in used_b or m1 == m2:
                continue
            if abs((d2 - d1).days) <= 3:
                used_b.add(idx)
                o1 = max(1.02, fo1 * vig_a)
                o2 = max(1.02, fo2 * vig_b)
                win = h1 and h2
                parlays.append((win, o1 * o2, (o1 * o2) if win else 0.0))
                break

    if not parlays:
        return {"name": name, "vig": label_vig, "n": 0}
    n = len(parlays)
    wins = sum(1 for w, _, _ in parlays if w)
    avg_win_odds = float(np.mean([o for w, o, _ in parlays if w])) if wins else 0.0
    pnl = np.array([r - 1.0 for _, _, r in parlays], dtype=float)
    cum = np.cumsum(pnl)
    peak = np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
    max_dd = float(np.max(peak - cum)) if len(cum) else 0.0
    max_lose = cur = 0
    for w, _, _ in parlays:
        if not w:
            cur += 1
            max_lose = max(max_lose, cur)
        else:
            cur = 0
    return {
        "name": name,
        "vig": label_vig,
        "n_parlays": n,
        "win_rate": round(wins / n, 4),
        "avg_win_mult": round(avg_win_odds, 3),
        "roi": round(float(np.sum(pnl) / n), 4),
        "max_lose_streak": max_lose,
        "max_drawdown_units": round(max_dd, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 11-season opening-line factor & 2-fold parlay stress test.")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Local Football-Data CSV cache directory.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "reports",
        help="Output directory for external_backtest_ac_report.json.",
    )
    args = parser.parse_args()

    print("Downloading/loading 10+ seasons of Top-5 European League PRE-MATCH OPENING odds (0 Odds API credits)...")
    df_e1 = _load_opening_dataset(ERA1_SEASONS, use_avg_fallback=False, cache_dir=args.cache_dir)
    df_e2 = _load_opening_dataset(ERA2_SEASONS, use_avg_fallback=False, cache_dir=args.cache_dir)
    df_e3 = _load_opening_dataset(ERA3_SEASONS, use_avg_fallback=True, cache_dir=args.cache_dir)
    df_10y = pd.concat([df_e1, df_e2], ignore_index=True)
    df_all11 = pd.concat([df_e1, df_e2, df_e3], ignore_index=True)

    print(f"Loaded Era 1 (16/17-20/21, pure Pinnacle open): {len(df_e1)} matches (with O/U2.5: {int(df_e1['has_o25'].sum())})")
    print(f"Loaded Era 2 (21/22-25/26, pure Pinnacle open): {len(df_e2)} matches (with O/U2.5: {int(df_e2['has_o25'].sum())})")
    print(f"Loaded Era 3 (26/27 live, Avg open):            {len(df_e3)} matches (with O/U2.5: {int(df_e3['has_o25'].sum())})")

    # === PART A: 10-YEAR MULTI-ERA STABILITY AUDIT ===
    print("\n=== PART A: MULTI-ERA PRE-MATCH OPENING-LINE STABILITY ===")
    summary_a = {}
    for era_name, df in [
        ("Era1_16_21_PinnacleOpen", df_e1),
        ("Era2_21_26_PinnacleOpen", df_e2),
        ("Era3_26_27_LiveAvgOpen", df_e3),
        ("Full10Y_16_26_PinnacleOpen", df_10y),
    ]:
        ou = df[df["has_o25"]]
        m_a1 = df[df["fav_prob"] >= 0.68]
        m_a1_75 = df[df["fav_prob"] >= 0.75]
        m_a2_si = ou[(ou["fav_prob"] >= 0.50) & (ou["fav_prob"] < 0.65) & ou["league"].isin(["SP1", "I1"]) & (ou["p_o25"] < 0.50)]
        m_a2_all = ou[(ou["fav_prob"] >= 0.50) & (ou["fav_prob"] < 0.65) & (ou["p_o25"] < 0.50)]
        m_mid_all = df[(df["fav_prob"] >= 0.50) & (df["fav_prob"] < 0.65)]
        m_danger = ou[(ou["fav_prob"] >= 0.50) & (ou["fav_prob"] < 0.65) & (ou["p_o25"] >= 0.65)]

        def _r(sub, fn):
            return (len(sub), round(float(np.mean(fn(sub))), 4)) if len(sub) else (0, None)

        summary_a[era_name] = {
            "total": len(df),
            "#1_strong_anchor_68": _r(m_a1, lambda s: s["fav_margin"] >= 1),
            "#1_super_anchor_75": _r(m_a1_75, lambda s: s["fav_margin"] >= 1),
            "#2_sp1_i1_low_ou_anti": _r(m_a2_si, lambda s: s["fav_margin"] <= 1),
            "#2_sp1_i1_low_ou_unbeaten": _r(m_a2_si, lambda s: s["fav_margin"] <= 0),
            "#2_all5_low_ou_anti": _r(m_a2_all, lambda s: s["fav_margin"] <= 1),
            "mid_all_anti": _r(m_mid_all, lambda s: s["fav_margin"] <= 1),
            "danger_high_ou65_anti": _r(m_danger, lambda s: s["fav_margin"] <= 1),
            "danger_high_ou65_blowout": _r(m_danger, lambda s: s["fav_margin"] >= 2),
        }
        print(f"\n[{era_name}] (n={len(df)})")
        for k, v in summary_a[era_name].items():
            if k == "total":
                continue
            cnt, val = v
            vstr = f"{val:.1%}" if val is not None else "N/A"
            print(f"  {k:28s}: n={cnt:4d} | rate={vstr}")

    # Opening vs Closing decay check on Era 2 (where both PSH and PSCH exist)
    both = df_e2.dropna(subset=["close_fav_prob"])
    op_68 = both[both["fav_prob"] >= 0.68]
    cl_68 = both[both["close_fav_prob"] >= 0.68]
    open_close_audit = {
        "era": "Era2_21_26",
        "open_68_n": len(op_68),
        "open_68_hit": round(float(np.mean(op_68["fav_margin"] >= 1)), 4) if len(op_68) else None,
        "close_68_n": len(cl_68),
        "close_68_hit": round(float(np.mean(cl_68["fav_margin"] >= 1)), 4) if len(cl_68) else None,
    }
    print("\n[Opening vs Closing Audit on 21/22-25/26]")
    print(f"  #1 >=68% Opening PSH:  n={len(op_68)}, hit={np.mean(op_68['fav_margin']>=1):.2%}")
    print(f"  #1 >=68% Closing PSCH: n={len(cl_68)}, hit={np.mean(cl_68['fav_margin']>=1):.2%}")

    # Per-season factor trajectory for 100% JSON-driven visualization (no hardcoded arrays)
    per_season: Dict[str, Dict[str, object]] = {}
    for s in ERA1_SEASONS + ERA2_SEASONS + ERA3_SEASONS:
        sub = df_all11[df_all11["season"] == s]
        ou_s = sub[sub["has_o25"]]
        s_a1 = sub[sub["fav_prob"] >= 0.68]
        s_a1_75 = sub[sub["fav_prob"] >= 0.75]
        s_a2_si = ou_s[(ou_s["fav_prob"] >= 0.50) & (ou_s["fav_prob"] < 0.65) & ou_s["league"].isin(["SP1", "I1"]) & (ou_s["p_o25"] < 0.50)]
        s_mid = sub[(sub["fav_prob"] >= 0.50) & (sub["fav_prob"] < 0.65)]
        s_dan = ou_s[(ou_s["fav_prob"] >= 0.50) & (ou_s["fav_prob"] < 0.65) & (ou_s["p_o25"] >= 0.65)]

        def _rs(frame: pd.DataFrame, fn) -> Tuple[int, Optional[float]]:
            return (len(frame), round(float(np.mean(fn(frame))), 4)) if len(frame) else (0, None)

        per_season[s] = {
            "label": f"{s[:2]}/{s[2:]}" + ("*" if s == "2627" else ""),
            "total": len(sub),
            "#1_super_anchor_75": _rs(s_a1_75, lambda x: x["fav_margin"] >= 1),
            "#1_strong_anchor_68": _rs(s_a1, lambda x: x["fav_margin"] >= 1),
            "#2_sp1_i1_low_ou_anti": _rs(s_a2_si, lambda x: x["fav_margin"] <= 1),
            "mid_all_anti": _rs(s_mid, lambda x: x["fav_margin"] <= 1),
            "danger_high_ou65_anti": _rs(s_dan, lambda x: x["fav_margin"] <= 1),
        }

    # === PART C: 2-FOLD PARLAY BANKROLL & DRAWDOWN STRESS TEST (Full 10Y Pure Pinnacle Opening) ===
    print("\n=== PART C: 2-FOLD PARLAY STRESS TEST (16/17-25/26 PURE PINNACLE OPENING ODDS) ===")
    ou10 = df_10y[df_10y["has_o25"]].copy()

    pool_1: List[Tuple[pd.Timestamp, str, bool, float]] = []
    pool_2_anti: List[Tuple[pd.Timestamp, str, bool, float]] = []
    pool_2_unb: List[Tuple[pd.Timestamp, str, bool, float]] = []

    for r in df_10y.itertuples(index=False):
        mid = f"{r.date.strftime('%Y%m%d')}_{r.league}_{r.HomeTeam}"
        if r.fav_prob >= 0.68:
            pool_1.append((r.date, mid, bool(r.fav_margin >= 1), 1.0 / r.fav_prob))

    for r in ou10.itertuples(index=False):
        if 0.50 <= r.fav_prob < 0.65 and r.league in ("SP1", "I1") and r.p_o25 < 0.50:
            mid = f"{r.date.strftime('%Y%m%d')}_{r.league}_{r.HomeTeam}"
            p_anti, p_unb = _poisson_anti_blowout_prob(r.fav_prob, r.p_o25)
            pool_2_anti.append((r.date, mid, bool(r.fav_margin <= 1), 1.0 / p_anti))
            pool_2_unb.append((r.date, mid, bool(r.fav_margin <= 0), 1.0 / p_unb))

    results_c = []
    # Test 3 vig regimes:
    # 1) Pinnacle low-vig (0.98 per leg -> ~4% parlay vig)
    # 2) Jingcai blind uniform vig (0.88 per leg -> ~22.6% parlay vig, worst-case floor)
    # 3) Jingcai selective Module-4 EV (0.88 on #1 favorite, 0.94 on #2 anti-blowout / 0.98 on #2 selective underdog)
    for lbl, v1, v2_anti, v2_unb in [
        ("Pinnacle Baseline (~2% vig/leg)", 0.98, 0.98, 0.98),
        ("High-Vig Blind Floor (12% vig/leg)", 0.88, 0.88, 0.88),
        ("Selective Pricing Filter (0.88/0.94/0.98)", 0.88, 0.94, 0.98),
    ]:
        results_c.append(_run_parlay_simulation(pool_1, "P1: #1 Anchor + #1 Anchor", v1, lbl))
        results_c.append(_run_mixed_parlay_simulation(pool_1, pool_2_anti, "P2: #1 Anchor + #2 SP1/I1 Anti-Blowout", v1, v2_anti, lbl))
        results_c.append(_run_parlay_simulation(pool_2_anti, "P3: #2 Anti-Blowout + #2 Anti-Blowout", v2_anti, lbl))
        results_c.append(_run_mixed_parlay_simulation(pool_2_unb, pool_2_anti, "P4: #2 Underdog Unb + #2 Anti (3x)", v2_unb, v2_anti, lbl))

    for res in results_c:
        print(
            f"  [{res['vig']}] {res['name']:40s} | N={res['n_parlays']:4d} | "
            f"WR={res['win_rate']:.1%} | AvgMult={res['avg_win_mult']:.2f}x | "
            f"ROI={res['roi']:+.1%} | MaxLose={res['max_lose_streak']:2d} | MaxDD={res['max_drawdown_units']:6.1f}u"
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "external_backtest_ac_report.json"
    out_path.write_text(
        json.dumps(
            {
                "data_coverage_caveats": {
                    "era1_era2_1x2": "Pure Pinnacle opening odds (PSH/PSD/PSA) across 16/17-25/26.",
                    "era1_ou25_coverage": "Football-Data CSVs for 16/17-18/19 omit Pinnacle P>2.5/P<2.5 columns; O/U 2.5 filters span 19/20-26/27.",
                    "era3_2627_live": "2026/27 live partial season uses market-average opening lines (AvgH/Avg>2.5) where Pinnacle opening columns are unavailable.",
                },
                "opening_vs_closing_audit": open_close_audit,
                "part_a": summary_a,
                "per_season": per_season,
                "part_c": results_c,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved full A+C JSON report to: {out_path}")


if __name__ == "__main__":
    main()
