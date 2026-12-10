"""Opening-to-Closing CLV Audit & Soft-Book Mispricing Study (v1.1).

Strictly operates on pre-match opening quotes (Pinnacle PSH/PAHH/P>2.5 vs.
Bet365 / Market Max / Market Avg opening quotes) and evaluates against:
  1. True Closing Line Value (CLV) relative to Shin-devigged Pinnacle closing quotes.
  2. Exact realized flat-stake ROI with quarter-line Asian Handicap settlement, SE, t-stat & p-value.
  3. Built-in upstream data-hygiene guards that explicitly detect & purge Football-Data.co.uk
     scraper glitches (e.g., 37 rows on 2025-11-28..12-01 where MaxAHA was erroneously logged as 22.00)
     and cross-handicap line mismatches.

Zero future data leakage. Zero paid API credits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm

from beidan.features.loader import LEAGUES, default_cache_dir, download_all_seasons
from beidan.match_analysis.devig import devig_shin

CLV_SEASONS: List[str] = ["1920", "2021", "2122", "2223", "2324", "2425", "2526"]
ERA_A_SEASONS: List[str] = ["1920", "2021", "2122"]
ERA_B_SEASONS: List[str] = ["2223", "2324", "2425", "2526"]

# Upstream data-hygiene thresholds for 2-way Asian Handicap & O/U 2.5 feeds
MAX_TWO_WAY_RATIO_VS_PIN: float = 1.15
MAX_AH_ODDS: float = 3.50
MAX_OU_ODDS: float = 4.00


def settle_asian_handicap(goal_diff: int, line: float, odds: float) -> float:
    """Return exact net profit per 1-unit stake for integer, half, or quarter Asian Handicap lines.

    Args:
        goal_diff: Goals scored by the backed side minus goals conceded by the backed side.
        line: Handicap applied to the backed side (e.g., +0.75, -0.5, +1.25).
        odds: Decimal odds (> 1.0).
    """
    q = round(line * 4)
    if abs(q) % 2 == 1:
        # Split quarter line evenly into two half-unit stakes
        return 0.5 * settle_asian_handicap(goal_diff, line - 0.25, odds) + 0.5 * settle_asian_handicap(
            goal_diff, line + 0.25, odds
        )
    adj = goal_diff + line
    if adj > 1e-9:
        return odds - 1.0
    if abs(adj) <= 1e-9:
        return 0.0
    return -1.0


@dataclass(frozen=True)
class StatSummary:
    """Compact statistical summary with SE, t-stat, and two-sided p-value."""

    n: int
    mean: float
    se: float
    t_stat: float
    p_value: float

    @classmethod
    def from_array(cls, vals: Sequence[float]) -> "StatSummary":
        arr = np.asarray(vals, dtype=float)
        arr = arr[np.isfinite(arr)]
        n = len(arr)
        if n == 0:
            return cls(0, 0.0, 0.0, 0.0, 1.0)
        mean = float(np.mean(arr))
        if n < 2:
            return cls(n, mean, 0.0, 0.0, 1.0)
        sd = float(np.std(arr, ddof=1))
        se = sd / math.sqrt(n)
        t_stat = (mean / se) if se > 1e-12 else 0.0
        p_val = float(2.0 * (1.0 - norm.cdf(abs(t_stat))))
        return cls(n, mean, se, t_stat, p_val)

    def to_dict(self) -> Dict[str, float]:
        return {
            "n": self.n,
            "mean": round(self.mean, 5),
            "se": round(self.se, 5),
            "t_stat": round(self.t_stat, 3),
            "p_value": round(self.p_value, 5),
        }


def load_clv_dataset(
    seasons: Sequence[str] = CLV_SEASONS,
    cache_dir: Optional[Path] = None,
    auto_download: bool = True,
) -> pd.DataFrame:
    """Load Top-5 League CSVs containing full Pinnacle + Soft-Book opening & closing quotes."""
    root = cache_dir or default_cache_dir()
    if auto_download:
        download_all_seasons(seasons=seasons, leagues=tuple(LEAGUES.keys()), cache_dir=root)

    frames: List[pd.DataFrame] = []
    req_cols = [
        "PSH", "PSD", "PSA", "PSCH", "PSCD", "PSCA",
        "B365H", "B365D", "B365A", "MaxH", "MaxD", "MaxA", "AvgH", "AvgD", "AvgA",
        "P>2.5", "P<2.5", "PC>2.5", "PC<2.5",
        "B365>2.5", "B365<2.5", "Max>2.5", "Max<2.5",
        "AHh", "AHCh", "PAHH", "PAHA", "PCAHH", "PCAHA",
        "B365AHH", "B365AHA", "MaxAHH", "MaxAHA", "AvgAHH", "AvgAHA",
    ]
    for season in seasons:
        for lg in LEAGUES:
            path = root / season / f"{lg}.csv"
            if not path.exists():
                continue
            df = pd.read_csv(path, encoding="utf-8-sig", on_bad_lines="skip")
            if "HomeTeam" not in df.columns or "FTHG" not in df.columns:
                continue
            df = df.dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG", "Date"]).copy()
            df["season"] = season
            df["league"] = lg
            parsed = pd.to_datetime(df["Date"], format="%d/%m/%Y", errors="coerce")
            m = parsed.isna()
            if m.any():
                parsed.loc[m] = pd.to_datetime(df.loc[m, "Date"], format="%d/%m/%y", errors="coerce")
            df["date"] = parsed
            df = df.dropna(subset=["date"])
            for col in ["FTHG", "FTAG"] + req_cols:
                df[col] = pd.to_numeric(df[col], errors="coerce") if col in df.columns else np.nan
            frames.append(df[["season", "league", "date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"] + req_cols])

    out = pd.concat(frames, ignore_index=True)
    out = out.dropna(subset=["FTHG", "FTAG", "PSH", "PSD", "PSA", "PSCH", "PSCD", "PSCA"]).copy()
    valid = (
        (out["PSH"] > 1.01) & (out["PSD"] > 1.01) & (out["PSA"] > 1.01)
        & (out["PSCH"] > 1.01) & (out["PSCD"] > 1.01) & (out["PSCA"] > 1.01)
    )
    out = out.loc[valid].sort_values(["date", "league", "HomeTeam"]).reset_index(drop=True)
    out["hg"] = out["FTHG"].astype(int)
    out["ag"] = out["FTAG"].astype(int)

    n = len(out)
    po_h, po_d, po_a = np.zeros(n), np.zeros(n), np.zeros(n)
    pc_h, pc_d, pc_a = np.zeros(n), np.zeros(n), np.zeros(n)
    po_o25, po_u25 = np.full(n, np.nan), np.full(n, np.nan)
    pc_o25, pc_u25 = np.full(n, np.nan), np.full(n, np.nan)
    po_ahh, po_aha = np.full(n, np.nan), np.full(n, np.nan)
    pc_ahh, pc_aha = np.full(n, np.nan), np.full(n, np.nan)

    arr_psh = out["PSH"].to_numpy(dtype=float)
    arr_psd = out["PSD"].to_numpy(dtype=float)
    arr_psa = out["PSA"].to_numpy(dtype=float)
    arr_psch = out["PSCH"].to_numpy(dtype=float)
    arr_pscd = out["PSCD"].to_numpy(dtype=float)
    arr_psca = out["PSCA"].to_numpy(dtype=float)
    arr_o25 = out["P>2.5"].to_numpy(dtype=float)
    arr_u25 = out["P<2.5"].to_numpy(dtype=float)
    arr_co25 = out["PC>2.5"].to_numpy(dtype=float)
    arr_cu25 = out["PC<2.5"].to_numpy(dtype=float)
    arr_pahh = out["PAHH"].to_numpy(dtype=float)
    arr_paha = out["PAHA"].to_numpy(dtype=float)
    arr_pcahh = out["PCAHH"].to_numpy(dtype=float)
    arr_pcaha = out["PCAHA"].to_numpy(dtype=float)

    for i in range(n):
        qo = devig_shin([arr_psh[i], arr_psd[i], arr_psa[i]])
        qc = devig_shin([arr_psch[i], arr_pscd[i], arr_psca[i]])
        po_h[i], po_d[i], po_a[i] = qo[0], qo[1], qo[2]
        pc_h[i], pc_d[i], pc_a[i] = qc[0], qc[1], qc[2]

        if np.isfinite(arr_o25[i]) and np.isfinite(arr_u25[i]) and arr_o25[i] > 1.01 and arr_u25[i] > 1.01:
            qou = devig_shin([arr_o25[i], arr_u25[i]])
            po_o25[i], po_u25[i] = qou[0], qou[1]
        if np.isfinite(arr_co25[i]) and np.isfinite(arr_cu25[i]) and arr_co25[i] > 1.01 and arr_cu25[i] > 1.01:
            qcou = devig_shin([arr_co25[i], arr_cu25[i]])
            pc_o25[i], pc_u25[i] = qcou[0], qcou[1]
        if np.isfinite(arr_pahh[i]) and np.isfinite(arr_paha[i]) and arr_pahh[i] > 1.01 and arr_paha[i] > 1.01:
            qah = devig_shin([arr_pahh[i], arr_paha[i]])
            po_ahh[i], po_aha[i] = qah[0], qah[1]
        if np.isfinite(arr_pcahh[i]) and np.isfinite(arr_pcaha[i]) and arr_pcahh[i] > 1.01 and arr_pcaha[i] > 1.01:
            qcah = devig_shin([arr_pcahh[i], arr_pcaha[i]])
            pc_ahh[i], pc_aha[i] = qcah[0], qcah[1]

    out["po_h"], out["po_d"], out["po_a"] = po_h, po_d, po_a
    out["pc_h"], out["pc_d"], out["pc_a"] = pc_h, pc_d, pc_a
    out["po_o25"], out["po_u25"] = po_o25, po_u25
    out["pc_o25"], out["pc_u25"] = pc_o25, pc_u25
    out["po_ahh"], out["po_aha"] = po_ahh, po_aha
    out["pc_ahh"], out["pc_aha"] = pc_ahh, pc_aha
    out["fav_is_h"] = (out["po_h"] >= out["po_a"]).astype(int)
    out["fav_prob"] = np.maximum(out["po_h"], out["po_a"])
    out["y_1x2"] = np.where(out["hg"] > out["ag"], 0, np.where(out["hg"] == out["ag"], 1, 2))
    return out


def audit_upstream_glitches(df: pd.DataFrame) -> Dict[str, int]:
    """Count anomalous upstream feed quotes purged by the 2-way sanity guard."""
    def _count(book_col: str, pin_col: str, max_odds: float) -> int:
        if book_col not in df.columns or pin_col not in df.columns:
            return 0
        b = df[book_col].to_numpy(dtype=float)
        p = df[pin_col].to_numpy(dtype=float)
        valid = np.isfinite(b) & np.isfinite(p) & (b > 1.01) & (p > 1.01)
        safe_ratio = np.divide(b, p, out=np.zeros_like(b), where=valid)
        bad = valid & ((b > max_odds) | (safe_ratio > MAX_TWO_WAY_RATIO_VS_PIN))
        return int(np.sum(bad))

    return {
        "MaxAHH_purged": _count("MaxAHH", "PAHH", MAX_AH_ODDS),
        "MaxAHA_purged": _count("MaxAHA", "PAHA", MAX_AH_ODDS),
        "B365AHH_purged": _count("B365AHH", "PAHH", MAX_AH_ODDS),
        "B365AHA_purged": _count("B365AHA", "PAHA", MAX_AH_ODDS),
        "MaxOver25_purged": _count("Max>2.5", "P>2.5", MAX_OU_ODDS),
        "MaxUnder25_purged": _count("Max<2.5", "P<2.5", MAX_OU_ODDS),
        "B365Over25_purged": _count("B365>2.5", "P>2.5", MAX_OU_ODDS),
        "B365Under25_purged": _count("B365<2.5", "P<2.5", MAX_OU_ODDS),
    }


def extract_upstream_glitch_log(df: pd.DataFrame) -> List[Dict[str, object]]:
    """Return row-level exclusion records for every anomalous quote purged by 2-way sanity guards."""
    checks = (
        ("MaxAHH", "PAHH", MAX_AH_ODDS),
        ("MaxAHA", "PAHA", MAX_AH_ODDS),
        ("B365AHH", "PAHH", MAX_AH_ODDS),
        ("B365AHA", "PAHA", MAX_AH_ODDS),
        ("Max>2.5", "P>2.5", MAX_OU_ODDS),
        ("Max<2.5", "P<2.5", MAX_OU_ODDS),
        ("B365>2.5", "P>2.5", MAX_OU_ODDS),
        ("B365<2.5", "P<2.5", MAX_OU_ODDS),
    )
    records: List[Dict[str, object]] = []
    for book_col, pin_col, max_odds in checks:
        if book_col not in df.columns or pin_col not in df.columns:
            continue
        b = df[book_col].to_numpy(dtype=float)
        p = df[pin_col].to_numpy(dtype=float)
        valid = np.isfinite(b) & np.isfinite(p) & (b > 1.01) & (p > 1.01)
        safe_ratio = np.divide(b, p, out=np.zeros_like(b), where=valid)
        bad_idx = np.flatnonzero(valid & ((b > max_odds) | (safe_ratio > MAX_TWO_WAY_RATIO_VS_PIN)))
        for idx in bad_idx:
            row = df.iloc[int(idx)]
            raw_b = float(b[idx])
            raw_p = float(p[idx])
            ratio = float(safe_ratio[idx])
            reasons = []
            if raw_b > max_odds:
                reasons.append(f"odds>{max_odds:.2f}")
            if ratio > MAX_TWO_WAY_RATIO_VS_PIN:
                reasons.append(f"ratio>{MAX_TWO_WAY_RATIO_VS_PIN:.2f}")
            date_val = row["date"] if "date" in df.columns else (row["Date"] if "Date" in df.columns else "")
            if hasattr(date_val, "strftime"):
                date_str = date_val.strftime("%Y-%m-%d")
            else:
                date_str = str(date_val)
            records.append(
                {
                    "season": str(row["season"]) if "season" in df.columns else "",
                    "league": str(row["league"]) if "league" in df.columns else "",
                    "date": date_str,
                    "home_team": str(row["HomeTeam"]) if "HomeTeam" in df.columns else "",
                    "away_team": str(row["AwayTeam"]) if "AwayTeam" in df.columns else "",
                    "field": book_col,
                    "pin_field": pin_col,
                    "raw_odds": round(raw_b, 4),
                    "pin_open_odds": round(raw_p, 4),
                    "ratio_vs_pin": round(ratio, 4),
                    "reason": ",".join(reasons),
                }
            )
    records.sort(key=lambda r: (r["season"], r["league"], r["date"], r["home_team"], r["field"]))
    return records


def eval_1x2_rule(
    df: pd.DataFrame,
    book_cols: Tuple[str, str, str],
    ev_threshold: float,
    side_filter: Optional[str] = None,
    row_mask: Optional[pd.Series] = None,
    odds_band: Optional[Tuple[float, float]] = None,
    one_bet_per_match: bool = True,
) -> Dict[str, object]:
    """Evaluate pre-match opening EV_open >= threshold bets on 1X2 for a bookmaker."""
    sub = df if row_mask is None else df.loc[row_mask]
    clvs: List[float] = []
    pnls: List[float] = []
    odds_taken: List[float] = []

    y_arr = sub["y_1x2"].to_numpy(dtype=int)
    fav_is_h = sub["fav_is_h"].to_numpy(dtype=int)
    b_arrs = [sub[c].to_numpy(dtype=float) for c in book_cols]
    po_arrs = [sub[c].to_numpy(dtype=float) for c in ("po_h", "po_d", "po_a")]
    pc_arrs = [sub[c].to_numpy(dtype=float) for c in ("pc_h", "pc_d", "pc_a")]

    for i in range(len(sub)):
        candidates: List[Tuple[float, int, float]] = []
        for side in range(3):
            o = b_arrs[side][i]
            if not np.isfinite(o) or o <= 1.01:
                continue
            if odds_band is not None and not (odds_band[0] <= o < odds_band[1]):
                continue
            is_fav = (side == 0 and fav_is_h[i] == 1) or (side == 2 and fav_is_h[i] == 0)
            if side_filter == "fav" and not is_fav:
                continue
            if side_filter == "underdog_or_draw" and is_fav:
                continue
            ev_open = o * po_arrs[side][i]
            if ev_open >= ev_threshold:
                candidates.append((float(ev_open), side, float(o)))

        if not candidates:
            continue
        selected = [max(candidates, key=lambda x: x[0])] if one_bet_per_match else candidates
        for _, side, o in selected:
            clvs.append(o * pc_arrs[side][i] - 1.0)
            pnls.append((o - 1.0) if y_arr[i] == side else -1.0)
            odds_taken.append(o)

    clv_s = StatSummary.from_array(clvs)
    roi_s = StatSummary.from_array(pnls)
    return {
        "n": roi_s.n,
        "avg_odds": round(float(np.mean(odds_taken)), 3) if odds_taken else 0.0,
        "clv_beat_rate": round(float(np.mean(np.array(clvs) > 0)), 4) if clvs else 0.0,
        "clv": clv_s.to_dict(),
        "roi": roi_s.to_dict(),
    }


def eval_ah_rule(
    df: pd.DataFrame,
    book_cols: Tuple[str, str],
    ev_threshold: float,
    underdog_only: bool = False,
    row_mask: Optional[pd.Series] = None,
    apply_sanity_guard: bool = True,
    one_bet_per_match: bool = True,
) -> Dict[str, object]:
    """Evaluate exact Asian Handicap bets on pre-match opening quotes vs Pinnacle closing AH."""
    sub = df if row_mask is None else df.loc[row_mask]
    sub = sub.dropna(subset=["AHh", "PAHH", "PAHA", "po_ahh", "po_aha", book_cols[0], book_cols[1]])
    clvs_same_line: List[float] = []
    line_moved_favorable: List[float] = []
    pnls: List[float] = []
    odds_taken: List[float] = []
    purged = 0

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
    bh = sub[book_cols[0]].to_numpy(dtype=float)
    ba = sub[book_cols[1]].to_numpy(dtype=float)
    fav_is_h = sub["fav_is_h"].to_numpy(dtype=int)

    for i in range(len(sub)):
        candidates: List[Tuple[float, int, float]] = []
        for side in (0, 1):
            is_underdog = (side == 1 and fav_is_h[i] == 1) or (side == 0 and fav_is_h[i] == 0)
            if underdog_only and not is_underdog:
                continue
            o = bh[i] if side == 0 else ba[i]
            pin_o = pahh[i] if side == 0 else paha[i]
            p_open = po_h[i] if side == 0 else po_a[i]
            if not np.isfinite(o) or o <= 1.01 or not np.isfinite(pin_o) or pin_o <= 1.01 or not np.isfinite(p_open):
                continue
            if apply_sanity_guard and (o > MAX_AH_ODDS or (o / pin_o) > MAX_TWO_WAY_RATIO_VS_PIN):
                purged += 1
                continue
            ev_open = o * p_open
            if ev_open >= ev_threshold:
                candidates.append((float(ev_open), side, float(o)))

        if not candidates:
            continue
        selected = [max(candidates, key=lambda x: x[0])] if one_bet_per_match else candidates
        for _, side, o in selected:
            gd = (hg[i] - ag[i]) if side == 0 else (ag[i] - hg[i])
            line = ahh[i] if side == 0 else -ahh[i]
            pnls.append(settle_asian_handicap(int(gd), float(line), float(o)))
            odds_taken.append(o)
            if np.isfinite(ahch[i]):
                if abs(ahch[i] - ahh[i]) < 1e-6:
                    p_close = pc_h[i] if side == 0 else pc_a[i]
                    if np.isfinite(p_close):
                        clvs_same_line.append(o * p_close - 1.0)
                        line_moved_favorable.append(1.0 if (o * p_close - 1.0) > 0 else 0.0)
                else:
                    c_line = ahch[i] if side == 0 else -ahch[i]
                    line_moved_favorable.append(1.0 if c_line < line else 0.0)

    clv_s = StatSummary.from_array(clvs_same_line)
    roi_s = StatSummary.from_array(pnls)
    return {
        "n": roi_s.n,
        "purged_glitches": purged,
        "avg_odds": round(float(np.mean(odds_taken)), 3) if odds_taken else 0.0,
        "favorable_close_rate": round(float(np.mean(line_moved_favorable)), 4) if line_moved_favorable else 0.0,
        "clv_same_line": clv_s.to_dict(),
        "roi": roi_s.to_dict(),
    }


def eval_ou25_rule(
    df: pd.DataFrame,
    book_cols: Tuple[str, str],
    ev_threshold: float,
    apply_sanity_guard: bool = True,
    one_bet_per_match: bool = True,
) -> Dict[str, object]:
    """Evaluate Over/Under 2.5 mispricing against Shin-devigged Pinnacle opening & closing totals."""
    sub = df.dropna(subset=["P>2.5", "P<2.5", "po_o25", "po_u25", "pc_o25", "pc_u25", book_cols[0], book_cols[1]])
    clvs: List[float] = []
    pnls: List[float] = []
    odds_taken: List[float] = []
    purged = 0

    tot = (sub["hg"] + sub["ag"]).to_numpy(dtype=int)
    pin_o = sub["P>2.5"].to_numpy(dtype=float)
    pin_u = sub["P<2.5"].to_numpy(dtype=float)
    po_o = sub["po_o25"].to_numpy(dtype=float)
    po_u = sub["po_u25"].to_numpy(dtype=float)
    pc_o = sub["pc_o25"].to_numpy(dtype=float)
    pc_u = sub["pc_u25"].to_numpy(dtype=float)
    bo = sub[book_cols[0]].to_numpy(dtype=float)
    bu = sub[book_cols[1]].to_numpy(dtype=float)

    for i in range(len(sub)):
        candidates: List[Tuple[float, float, float, bool]] = []
        for o, p_ref, p_open, p_close, won in (
            (bo[i], pin_o[i], po_o[i], pc_o[i], bool(tot[i] > 2)),
            (bu[i], pin_u[i], po_u[i], pc_u[i], bool(tot[i] <= 2)),
        ):
            if not np.isfinite(o) or o <= 1.01 or not np.isfinite(p_ref) or p_ref <= 1.01:
                continue
            if apply_sanity_guard and (o > MAX_OU_ODDS or (o / p_ref) > MAX_TWO_WAY_RATIO_VS_PIN):
                purged += 1
                continue
            ev_open = o * p_open
            if ev_open >= ev_threshold:
                candidates.append((float(ev_open), float(o), float(p_close), won))

        if not candidates:
            continue
        selected = [max(candidates, key=lambda x: x[0])] if one_bet_per_match else candidates
        for _, o, p_close, won in selected:
            clvs.append(o * p_close - 1.0)
            pnls.append((o - 1.0) if won else -1.0)
            odds_taken.append(o)

    clv_s = StatSummary.from_array(clvs)
    roi_s = StatSummary.from_array(pnls)
    return {
        "n": roi_s.n,
        "purged_glitches": purged,
        "avg_odds": round(float(np.mean(odds_taken)), 3) if odds_taken else 0.0,
        "clv_beat_rate": round(float(np.mean(np.array(clvs) > 0)), 4) if clvs else 0.0,
        "clv": clv_s.to_dict(),
        "roi": roi_s.to_dict(),
    }


def run_full_clv_study(df: Optional[pd.DataFrame] = None) -> Dict[str, object]:
    """Run all 6 CLV, soft-book mispricing, calibration, and cross-era stability experiments."""
    data = df if df is not None else load_clv_dataset()

    mask_anchor68 = data["fav_prob"] >= 0.68
    mask_sp1_i1_low = (
        (data["fav_prob"] >= 0.50)
        & (data["fav_prob"] < 0.65)
        & data["league"].isin(["SP1", "I1"])
        & (data["po_o25"] < 0.50)
    )
    mask_all_low = (data["fav_prob"] >= 0.50) & (data["fav_prob"] < 0.65) & (data["po_o25"] < 0.50)
    mask_high_danger = (data["fav_prob"] >= 0.50) & (data["fav_prob"] < 0.65) & (data["po_o25"] >= 0.65)

    # Exp 1: Pure Pinnacle Opening vs Pinnacle Closing CLV Audit
    exp1 = {
        "Pin_Open_#1_StrongAnchor68_1X2": eval_1x2_rule(data, ("PSH", "PSD", "PSA"), 0.0, "fav", mask_anchor68),
        "Pin_Open_#2_SP1_I1_LowO25_UnderdogAH": eval_ah_rule(data, ("PAHH", "PAHA"), 0.0, True, mask_sp1_i1_low),
        "Pin_Open_All5_LowO25_UnderdogAH": eval_ah_rule(data, ("PAHH", "PAHA"), 0.0, True, mask_all_low),
        "Pin_Open_Danger_HighO25_UnderdogAH": eval_ah_rule(data, ("PAHH", "PAHA"), 0.0, True, mask_high_danger),
    }

    # Exp 2: Soft-Book 1X2 Mispricing Capture + Odds-Band Decomposition
    exp2 = {
        "B365_All1X2_EV>=1.00": eval_1x2_rule(data, ("B365H", "B365D", "B365A"), 1.00),
        "B365_All1X2_EV>=1.02": eval_1x2_rule(data, ("B365H", "B365D", "B365A"), 1.02),
        "MarketMax_All1X2_EV>=1.00": eval_1x2_rule(data, ("MaxH", "MaxD", "MaxA"), 1.00),
        "MarketMax_All1X2_EV>=1.02": eval_1x2_rule(data, ("MaxH", "MaxD", "MaxA"), 1.02),
        "MarketMax_1X2_Odds[1.0,2.0)_EV>=1.00": eval_1x2_rule(data, ("MaxH", "MaxD", "MaxA"), 1.00, odds_band=(1.01, 2.0)),
        "MarketMax_1X2_Odds[1.0,2.0)_EV>=1.02": eval_1x2_rule(data, ("MaxH", "MaxD", "MaxA"), 1.02, odds_band=(1.01, 2.0)),
        "MarketMax_1X2_Odds[2.0,3.0)_EV>=1.00": eval_1x2_rule(data, ("MaxH", "MaxD", "MaxA"), 1.00, odds_band=(2.0, 3.0)),
        "MarketMax_1X2_Odds[3.0,5.0)_EV>=1.00": eval_1x2_rule(data, ("MaxH", "MaxD", "MaxA"), 1.00, odds_band=(3.0, 5.0)),
        "MarketMax_1X2_Odds[5.0,inf)_EV>=1.00": eval_1x2_rule(data, ("MaxH", "MaxD", "MaxA"), 1.00, odds_band=(5.0, 999.0)),
    }

    # Exp 3: Clean Quarter-Line Asian Handicap Mispricing Capture (sanity-guarded)
    exp3 = {
        "B365AH_AllAH_EV>=1.00": eval_ah_rule(data, ("B365AHH", "B365AHA"), 1.00, False),
        "B365AH_UnderdogAH_EV>=1.00": eval_ah_rule(data, ("B365AHH", "B365AHA"), 1.00, True),
        "CleanMaxAH_AllAH_EV>=1.00": eval_ah_rule(data, ("MaxAHH", "MaxAHA"), 1.00, False),
        "CleanMaxAH_UnderdogAH_EV>=1.00": eval_ah_rule(data, ("MaxAHH", "MaxAHA"), 1.00, True),
        "CleanMaxAH_AllAH_EV>=1.01": eval_ah_rule(data, ("MaxAHH", "MaxAHA"), 1.01, False),
        "CleanMaxAH_AllAH_EV>=1.02": eval_ah_rule(data, ("MaxAHH", "MaxAHA"), 1.02, False),
        "CleanMaxAH_UnderdogAH_EV>=1.02": eval_ah_rule(data, ("MaxAHH", "MaxAHA"), 1.02, True),
        "CleanMaxAH_AllAH_EV>=1.03": eval_ah_rule(data, ("MaxAHH", "MaxAHA"), 1.03, False),
        "CleanMaxAH_UnderdogAH_EV>=1.03": eval_ah_rule(data, ("MaxAHH", "MaxAHA"), 1.03, True),
    }

    # Exp 4: Clean O/U 2.5 Mispricing Capture (sanity-guarded)
    exp4 = {
        "B365_OU25_EV>=1.00": eval_ou25_rule(data, ("B365>2.5", "B365<2.5"), 1.00),
        "CleanMax_OU25_EV>=1.00": eval_ou25_rule(data, ("Max>2.5", "Max<2.5"), 1.00),
        "CleanMax_OU25_EV>=1.02": eval_ou25_rule(data, ("Max>2.5", "Max<2.5"), 1.02),
    }

    # Exp 5: Pinnacle Closing Shin Calibration & Retail Shading Asymmetry
    calibration: Dict[str, Dict[str, float]] = {}
    for label, lo, hi in [
        ("longshot (<15%)", 0.0, 0.15),
        ("underdog (15-30%)", 0.15, 0.30),
        ("balanced (30-50%)", 0.30, 0.50),
        ("mid_fav (50-68%)", 0.50, 0.68),
        ("strong_fav (>=68%)", 0.68, 1.01),
    ]:
        ps: List[float] = []
        ys: List[float] = []
        for r in data.itertuples(index=False):
            for side, pc in enumerate((r.pc_h, r.pc_d, r.pc_a)):
                if lo <= pc < hi:
                    ps.append(pc)
                    ys.append(1.0 if r.y_1x2 == side else 0.0)
        mean_p = float(np.mean(ps)) if ps else 0.0
        hit = float(np.mean(ys)) if ys else 0.0
        calibration[label] = {
            "n": len(ps),
            "mean_shin_close": round(mean_p, 4),
            "actual_hit_rate": round(hit, 4),
            "diff_pp": round((hit - mean_p) * 100.0, 2),
        }

    shading: Dict[str, Dict[str, Dict[str, float]]] = {}
    for bname, bcols in [
        ("B365", ("B365H", "B365D", "B365A")),
        ("MarketAvg", ("AvgH", "AvgD", "AvgA")),
        ("MarketMax", ("MaxH", "MaxD", "MaxA")),
    ]:
        buckets: Dict[str, List[float]] = {
            "strong_fav (>=68%)": [],
            "mid_fav (50-68%)": [],
            "balanced (30-50%)": [],
            "underdog (15-30%)": [],
            "longshot (<15%)": [],
        }
        for r in data.itertuples(index=False):
            for o, p in (
                (getattr(r, bcols[0]), r.po_h),
                (getattr(r, bcols[1]), r.po_d),
                (getattr(r, bcols[2]), r.po_a),
            ):
                if not np.isfinite(o) or o <= 1.01:
                    continue
                ev = o * p
                if p >= 0.68:
                    buckets["strong_fav (>=68%)"].append(ev)
                elif p >= 0.50:
                    buckets["mid_fav (50-68%)"].append(ev)
                elif p >= 0.30:
                    buckets["balanced (30-50%)"].append(ev)
                elif p >= 0.15:
                    buckets["underdog (15-30%)"].append(ev)
                else:
                    buckets["longshot (<15%)"].append(ev)
        shading[bname] = {
            k: {
                "n": len(v),
                "mean_ev": round(float(np.mean(v)), 4),
                "pct_pos_ev": round(float(np.mean(np.array(v) >= 1.0)), 4),
            }
            for k, v in buckets.items()
        }

    # Exp 6: Cross-Era Temporal Stability (Era A: 19/20-21/22 vs Era B: 22/23-25/26)
    era_a = data[data["season"].isin(ERA_A_SEASONS)]
    era_b = data[data["season"].isin(ERA_B_SEASONS)]
    exp6 = {
        "EraA_1920_2122": {
            "n_matches": len(era_a),
            "Max1X2_Odds<2.0_EV>=1.00": eval_1x2_rule(era_a, ("MaxH", "MaxD", "MaxA"), 1.00, odds_band=(1.01, 2.0)),
            "CleanMaxAH_All_EV>=1.02": eval_ah_rule(era_a, ("MaxAHH", "MaxAHA"), 1.02, False),
            "CleanMaxOU25_EV>=1.00": eval_ou25_rule(era_a, ("Max>2.5", "Max<2.5"), 1.00),
        },
        "EraB_2223_2526": {
            "n_matches": len(era_b),
            "Max1X2_Odds<2.0_EV>=1.00": eval_1x2_rule(era_b, ("MaxH", "MaxD", "MaxA"), 1.00, odds_band=(1.01, 2.0)),
            "CleanMaxAH_All_EV>=1.02": eval_ah_rule(era_b, ("MaxAHH", "MaxAHA"), 1.02, False),
            "CleanMaxOU25_EV>=1.00": eval_ou25_rule(era_b, ("Max>2.5", "Max<2.5"), 1.00),
        },
    }

    return {
        "n_matches": len(data),
        "seasons": list(CLV_SEASONS),
        "data_hygiene_audit": audit_upstream_glitches(data),
        "exp1_pinnacle_clv": exp1,
        "exp2_softbook_1x2": exp2,
        "exp3_softbook_ah": exp3,
        "exp4_softbook_ou25": exp4,
        "exp5_shin_calibration": calibration,
        "exp5_retail_shading_asymmetry": shading,
        "exp6_cross_era_stability": exp6,
    }
