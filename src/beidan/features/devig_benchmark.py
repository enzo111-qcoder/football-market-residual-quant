"""5-Method Market De-Vigging & Favorite-Longshot Calibration Benchmark (v1.2).

Compares five canonical de-vigging models head-to-head on 7 consecutive Top-5 League
seasons (19/20-25/26, N=11,597 matches, 34,791 outcomes):
  1. proportional  - standard multiplicative normalization (equal % vig)
  2. shin          - Shin (1993) insider-trading equilibrium
  3. odds_ratio    - Cheung (2015) / Clarke et al. (2017) constant log-odds shift
  4. power         - power-law normalization (sum q_i^k = 1)
  5. additive      - Equal-Margin / Buchdahl MWPO linear probability subtraction

Evaluates both probabilistic calibration (LogLoss, Brier Score, 10-bin ECE, bucket bias)
and downstream multi-book soft-book line-shopping CLV & realized flat-stake ROI.
Zero future leakage. Zero paid API credits.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from beidan.features.clv_audit import (
    CLV_SEASONS,
    ERA_A_SEASONS,
    ERA_B_SEASONS,
    StatSummary,
    load_clv_dataset,
)
from beidan.match_analysis.devig import devig_odds

DEVIG_METHODS: Tuple[str, ...] = (
    "proportional",
    "shin",
    "odds_ratio",
    "power",
    "additive",
)

CALIBRATION_BUCKETS: Tuple[Tuple[str, float, float], ...] = (
    ("longshot (<15%)", 0.0, 0.15),
    ("underdog (15-30%)", 0.15, 0.30),
    ("balanced (30-50%)", 0.30, 0.50),
    ("mid_fav (50-68%)", 0.50, 0.68),
    ("strong_fav (>=68%)", 0.68, 1.01),
)


def compute_calibration_metrics(probs: np.ndarray, y_1x2: np.ndarray) -> Dict[str, object]:
    """Compute LogLoss, Brier Score, 10-bin ECE, and 5-bucket calibration bias."""
    n = len(y_1x2)
    p_true = np.clip(probs[np.arange(n), y_1x2], 1e-12, 1.0)
    log_loss = float(-np.mean(np.log(p_true)))

    y_oh = np.eye(3, dtype=float)[y_1x2]
    brier = float(np.mean(np.sum((probs - y_oh) ** 2, axis=1)))

    pf = probs.ravel()
    yf = y_oh.ravel()
    total_n = len(pf)

    ece = 0.0
    for b_lo in np.linspace(0.0, 0.9, 10):
        b_hi = b_lo + 0.1 + (0.01 if b_lo > 0.85 else 0.0)
        mask = (pf >= b_lo) & (pf < b_hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / total_n) * abs(float(np.mean(yf[mask])) - float(np.mean(pf[mask])))

    bucket_stats: Dict[str, Dict[str, float]] = {}
    for label, lo, hi in CALIBRATION_BUCKETS:
        mask = (pf >= lo) & (pf < hi)
        cnt = int(np.sum(mask))
        mean_p = float(np.mean(pf[mask])) if cnt > 0 else 0.0
        actual = float(np.mean(yf[mask])) if cnt > 0 else 0.0
        bucket_stats[label] = {
            "n": cnt,
            "mean_pred": round(mean_p, 4),
            "actual_hit": round(actual, 4),
            "error_pp": round((actual - mean_p) * 100.0, 2),
        }

    return {
        "n_matches": n,
        "n_outcomes": total_n,
        "log_loss": round(log_loss, 5),
        "brier_score": round(brier, 5),
        "ece_10bin_pp": round(ece * 100.0, 3),
        "buckets": bucket_stats,
    }


def _devig_matrix(odds_matrix: np.ndarray, method: str) -> np.ndarray:
    """Apply a named de-vigging method row-wise to an (N, 3) decimal odds matrix."""
    return np.vstack([devig_odds(row, method=method) for row in odds_matrix])


def _eval_line_shopping(
    p_open: np.ndarray,
    p_close: np.ndarray,
    max_odds: np.ndarray,
    y_1x2: np.ndarray,
    ev_threshold: float,
    odds_band: Tuple[float, float],
) -> Dict[str, object]:
    """Evaluate MarketMax 1X2 bets triggered on opening fair probabilities against closing fair probs."""
    clvs: List[float] = []
    pnls: List[float] = []
    odds_taken: List[float] = []
    lo, hi = odds_band

    for i in range(len(y_1x2)):
        for side in range(3):
            o = float(max_odds[i, side])
            if not np.isfinite(o) or o < lo or o >= hi:
                continue
            if o * float(p_open[i, side]) >= ev_threshold:
                clvs.append(o * float(p_close[i, side]) - 1.0)
                pnls.append((o - 1.0) if y_1x2[i] == side else -1.0)
                odds_taken.append(o)

    clv_s = StatSummary.from_array(clvs)
    roi_s = StatSummary.from_array(pnls)
    return {
        "n": roi_s.n,
        "avg_odds": round(float(np.mean(odds_taken)), 3) if odds_taken else 0.0,
        "clv": clv_s.to_dict(),
        "roi": roi_s.to_dict(),
    }


def run_devig_benchmark(df: Optional[pd.DataFrame] = None) -> Dict[str, object]:
    """Run the complete v1.2 5-method de-vigging calibration & downstream ROI benchmark."""
    data = df if df is not None else load_clv_dataset()
    y = data["y_1x2"].to_numpy(dtype=int)
    open_odds = data[["PSH", "PSD", "PSA"]].to_numpy(dtype=float)
    close_odds = data[["PSCH", "PSCD", "PSCA"]].to_numpy(dtype=float)
    max_odds = data[["MaxH", "MaxD", "MaxA"]].to_numpy(dtype=float)

    era_a_mask = data["season"].isin(ERA_A_SEASONS).to_numpy()
    era_b_mask = data["season"].isin(ERA_B_SEASONS).to_numpy()

    calibration_results: Dict[str, object] = {}
    downstream_results: Dict[str, Dict[str, object]] = {}
    cross_era_results: Dict[str, Dict[str, object]] = {}

    slices = [
        ("All_1X2_EV>=1.00", 1.00, (1.01, 999.0)),
        ("All_1X2_EV>=1.02", 1.02, (1.01, 999.0)),
        ("Odds<2.0_EV>=1.00", 1.00, (1.01, 2.0)),
        ("Odds>=5.0_EV>=1.00", 1.00, (5.0, 999.0)),
        ("Odds>=5.0_EV>=1.02", 1.02, (5.0, 999.0)),
    ]

    for method in DEVIG_METHODS:
        p_open = _devig_matrix(open_odds, method)
        p_close = _devig_matrix(close_odds, method)

        calibration_results[method] = compute_calibration_metrics(p_close, y)
        downstream_results[method] = {
            name: _eval_line_shopping(p_open, p_close, max_odds, y, thr, band)
            for name, thr, band in slices
        }

        cross_era_results[method] = {}
        for era_label, mask in (("EraA_1920_2122", era_a_mask), ("EraB_2223_2526", era_b_mask)):
            cal_era = compute_calibration_metrics(p_close[mask], y[mask])
            ls_era = _eval_line_shopping(
                p_open[mask], p_close[mask], max_odds[mask], y[mask], 1.00, (1.01, 2.0)
            )
            cross_era_results[method][era_label] = {
                "n_matches": int(np.sum(mask)),
                "close_ece_pp": cal_era["ece_10bin_pp"],
                "max_1x2_under_2_0": ls_era,
            }

    return {
        "n_matches": len(data),
        "n_outcomes": len(data) * 3,
        "seasons": list(CLV_SEASONS),
        "methods": list(DEVIG_METHODS),
        "closing_calibration": calibration_results,
        "downstream_line_shopping": downstream_results,
        "cross_era_stability": cross_era_results,
    }
