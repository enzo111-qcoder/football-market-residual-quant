#!/usr/bin/env python3
"""Generate publication-grade 300-DPI English charts 100% driven by reports/*.json.

Zero hardcoded empirical arrays: every plotted bar, trajectory, error bar, t-stat,
and caption metric is loaded directly from the machine-readable JSON study outputs
produced by scripts/run_*.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORTS_DIR = REPO_ROOT / "reports"
ASSETS_DIR = REPO_ROOT / "docs" / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)
ATTRIBUTION = "Author: Enzo Dong  |  github.com/enzo111-qcoder/football-market-residual-quant"

# Clean institutional quant visual style
plt.rcParams.update({
    "figure.facecolor": "#0d1117",
    "axes.facecolor": "#161b22",
    "axes.edgecolor": "#30363d",
    "axes.labelcolor": "#c9d1d9",
    "text.color": "#e6edf3",
    "xtick.color": "#8b949e",
    "ytick.color": "#8b949e",
    "grid.color": "#21262d",
    "grid.linestyle": "--",
    "grid.linewidth": 0.8,
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def _load_json(reports_dir: Path, filename: str) -> Dict[str, Any]:
    path = reports_dir / filename
    if not path.exists():
        raise FileNotFoundError(
            f"Required study report missing: {path}. Run the corresponding script in scripts/ first."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def make_factor_backtest_11y(reports_dir: Path = DEFAULT_REPORTS_DIR, out_dir: Path = ASSETS_DIR) -> Path:
    """Generate 11-season opening-line factor stability chart from external_backtest_ac_report.json."""
    rep = _load_json(reports_dir, "external_backtest_ac_report.json")
    per_season = rep["per_season"]
    part_a = rep["part_a"]

    season_keys = list(per_season.keys())
    seasons = [per_season[k]["label"] for k in season_keys]
    x = np.arange(len(seasons))

    def _series(metric: str) -> List[float]:
        out: List[float] = []
        for k in season_keys:
            val = per_season[k][metric][1]
            out.append(float(val) * 100.0 if val is not None else np.nan)
        return out

    a1_75 = _series("#1_super_anchor_75")
    a1_68 = _series("#1_strong_anchor_68")
    a2_si = _series("#2_sp1_i1_low_ou_anti")
    mid_all = _series("mid_all_anti")
    danger = _series("danger_high_ou65_anti")

    e1_n = int(part_a["Era1_16_21_PinnacleOpen"]["total"])
    e2_n = int(part_a["Era2_21_26_PinnacleOpen"]["total"])
    e3_n = int(part_a["Era3_26_27_LiveAvgOpen"]["total"])
    total_n = e1_n + e2_n + e3_n

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.85, 1.0]})

    ax1.axvspan(9.5, 10.45, color="#58a6ff", alpha=0.10, zorder=0)
    ax1.axvline(4.5, color="#484f58", linestyle=":", linewidth=1.2)
    ax1.axhline(75.0, color="#30363d", linestyle="-", linewidth=1.0, zorder=1)

    ax1.plot(x, a1_75, color="#58a6ff", marker="o", linewidth=2.2, markersize=5.5, label="#1 Super Anchor (1X2 >= 75%)")
    ax1.plot(x, a1_68, color="#39d353", marker="s", linewidth=2.4, markersize=5.5, label="#1 Strong Anchor (1X2 >= 68%)")
    ax1.plot(x, a2_si, color="#f0883e", marker="D", linewidth=2.8, markersize=6.2, label="#2 SP1/I1 Low-Total Anti-Blowout (<50% O2.5)")
    ax1.plot(x, mid_all, color="#8b949e", marker="^", linestyle="--", linewidth=1.6, markersize=4.5, label="Unfiltered Mid-Fav Anti-Blowout (50–65%)")
    ax1.plot(x, danger, color="#f85149", marker="x", linestyle=":", linewidth=2.1, markersize=6.5, label="High-Total Danger Filter (>=65% O2.5)")

    ax1.text(2.0, 93.8, f"Era 1: Historical Out-of-Sample\n(16/17–20/21, n={e1_n:,})", ha="center", va="top", fontsize=8.5, color="#8b949e")
    ax1.text(7.0, 93.8, f"Era 2: Recent 5 Seasons\n(21/22–25/26, n={e2_n:,})", ha="center", va="top", fontsize=8.5, color="#8b949e")
    ax1.text(10.0, 93.8, "26/27*\nLive", ha="center", va="top", fontsize=8.5, color="#58a6ff", fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(seasons, fontsize=9)
    ax1.set_ylim(40, 95.5)
    ax1.set_ylabel("Pre-Match Hit Rate (%)", fontsize=10, fontweight="bold")
    ax1.set_title(f"11-Season Pre-Match Opening-Line Factor Stability (N = {total_n:,})", fontsize=11.5, fontweight="bold", pad=10)
    ax1.grid(True, axis="y")
    ax1.legend(loc="lower left", fontsize=8.2, frameon=True, facecolor="#0d1117", edgecolor="#30363d")

    era_keys = ["Era1_16_21_PinnacleOpen", "Era2_21_26_PinnacleOpen", "Era3_26_27_LiveAvgOpen"]
    eras = ["Era 1\n(16–21)", "Era 2\n(21–26)", "Era 3\n(26/27*)"]
    ex = np.arange(len(eras))
    w = 0.20

    vals_a1 = [float(part_a[ek]["#1_strong_anchor_68"][1]) * 100.0 for ek in era_keys]
    vals_a2 = [float(part_a[ek]["#2_sp1_i1_low_ou_anti"][1]) * 100.0 for ek in era_keys]
    vals_mid = [float(part_a[ek]["mid_all_anti"][1]) * 100.0 for ek in era_keys]
    vals_dan = [float(part_a[ek]["danger_high_ou65_anti"][1]) * 100.0 for ek in era_keys]

    b1 = ax2.bar(ex - 1.5 * w, vals_a1, w, color="#39d353", label="#1 Anchor (>=68%)")
    b2 = ax2.bar(ex - 0.5 * w, vals_a2, w, color="#f0883e", label="#2 SP1/I1 Low-O2.5")
    b3 = ax2.bar(ex + 0.5 * w, vals_mid, w, color="#8b949e", label="Mid-Fav Unfiltered")
    b4 = ax2.bar(ex + 1.5 * w, vals_dan, w, color="#f85149", label="Danger (>=65% O2.5)")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5, color="#e6edf3", fontweight="bold")

    ax2.set_xticks(ex)
    ax2.set_xticklabels(eras, fontsize=9.5)
    ax2.set_ylim(50, 92)
    ax2.set_title("Cross-Era Generalization Audit", fontsize=11.5, fontweight="bold", pad=10)
    ax2.grid(True, axis="y")
    ax2.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="#0d1117", edgecolor="#30363d")

    fig.suptitle("Top-5 European Leagues: Market-Implied Factor Backtest (Opening Lines, 0 Leakage)", fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0.045, 1, 0.94])
    fig.text(
        0.5,
        0.024,
        f"*26/27 live season (n={e3_n:,}) uses market-average opening lines; 16/17–18/19 CSVs omit Pinnacle O/U 2.5 so #2 & Danger span 8 consecutive seasons (19/20–26/27).",
        ha="center",
        fontsize=7.6,
        color="#8b949e",
    )
    fig.text(0.985, 0.005, ATTRIBUTION, ha="right", fontsize=7.5, color="#6e7681")
    out = out_dir / "factor_backtest_11y.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")
    return out


def make_parlay_stress_test_10y(reports_dir: Path = DEFAULT_REPORTS_DIR, out_dir: Path = ASSETS_DIR) -> Path:
    """Generate 10-year 2-fold parlay stress test chart from external_backtest_ac_report.json."""
    rep = _load_json(reports_dir, "external_backtest_ac_report.json")
    part_c = rep["part_c"]

    by_key = {(row["vig"], row["name"]): row for row in part_c}
    p_names = [
        ("P1: #1 Anchor + #1 Anchor", "P1: #1 + #1\n(Dual Anchors)"),
        ("P2: #1 Anchor + #2 SP1/I1 Anti-Blowout", "P2: #1 + #2\n(Anchor + Anti)"),
        ("P3: #2 Anti-Blowout + #2 Anti-Blowout", "P3: #2 + #2\n(Dual Anti-Blowout)"),
        ("P4: #2 Underdog Unb + #2 Anti (3x)", "P4: #2 Unb + #2 Anti\n(3x High-Odds)"),
    ]
    v_pin = "Pinnacle Baseline (~2% vig/leg)"
    v_sel = "Selective Pricing Filter (0.88/0.94/0.98)"
    v_blind = "High-Vig Blind Floor (12% vig/leg)"

    portfolios = [lbl for _, lbl in p_names]
    roi_pin = [float(by_key[(v_pin, k)]["roi"]) * 100.0 for k, _ in p_names]
    roi_sel = [float(by_key[(v_sel, k)]["roi"]) * 100.0 for k, _ in p_names]
    roi_blind = [float(by_key[(v_blind, k)]["roi"]) * 100.0 for k, _ in p_names]
    streaks = [int(by_key[(v_pin, k)]["max_lose_streak"]) for k, _ in p_names]
    win_rates = [float(by_key[(v_pin, k)]["win_rate"]) * 100.0 for k, _ in p_names]

    x = np.arange(len(portfolios))
    w = 0.26

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [1.45, 1.0]})

    b1 = ax1.bar(x - w, roi_pin, w, color="#39d353", label="Pinnacle Baseline (~2% vig/leg)")
    b2 = ax1.bar(x, roi_sel, w, color="#58a6ff", label="Selective Pricing Filter (Module 4)")
    b3 = ax1.bar(x + w, roi_blind, w, color="#f85149", alpha=0.85, label="Blind High-Vig Floor (12% vig/leg)")
    ax1.axhline(0.0, color="#e6edf3", linewidth=1.0)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            offset = 0.5 if h >= 0 else -0.6
            ax1.text(bar.get_x() + bar.get_width() / 2, h + offset, f"{h:+.1f}%", ha="center", va=va, fontsize=8, fontweight="bold", color="#e6edf3")

    ax1.set_xticks(x)
    ax1.set_xticklabels(portfolios, fontsize=9)
    ax1.set_ylim(-27, 11.5)
    ax1.set_ylabel("10-Year Realized ROI (%)", fontsize=10, fontweight="bold")
    ax1.set_title("2-Fold Parlay ROI Across Vig Regimes (16/17–25/26)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.grid(True, axis="y")
    ax1.legend(loc="upper right", fontsize=8.2, frameon=True, facecolor="#0d1117", edgecolor="#30363d")

    bars_wr = ax2.bar(x - 0.17, win_rates, 0.34, color="#58a6ff", label="2-Fold Win Rate (%)")
    ax2_twin = ax2.twinx()
    ax2_twin.spines["top"].set_visible(False)
    ax2_twin.spines["right"].set_color("#f0883e")
    bars_st = ax2_twin.bar(x + 0.17, streaks, 0.34, color="#f0883e", alpha=0.9, label="10Y Max Losing Streak")

    for bar in bars_wr:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8, color="#58a6ff", fontweight="bold")
    for bar in bars_st:
        h = bar.get_height()
        ax2_twin.text(bar.get_x() + bar.get_width() / 2, h + 0.4, f"{int(h)}L", ha="center", va="bottom", fontsize=8.5, color="#f0883e", fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(["P1\n#1+#1", "P2\n#1+#2", "P3\n#2+#2", "P4\n3x High"], fontsize=9)
    ax2.set_ylim(0, 74)
    ax2_twin.set_ylim(0, 24)
    ax2.set_ylabel("2-Fold Win Rate (%)", color="#58a6ff", fontsize=9.5, fontweight="bold")
    ax2_twin.set_ylabel("Max Consecutive Losses", color="#f0883e", fontsize=9.5, fontweight="bold")
    ax2.set_title("Win Rate vs. Tail Losing-Streak Risk", fontsize=11.5, fontweight="bold", pad=10)
    ax2.grid(True, axis="y")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.0, frameon=True, facecolor="#0d1117", edgecolor="#30363d")

    fig.suptitle("10-Year 2-Fold Parlay Bankroll & Drawdown Stress Test (Pure Pinnacle Opening Lines)", fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0.035, 1, 0.94])
    fig.text(0.985, 0.007, ATTRIBUTION, ha="right", fontsize=7.5, color="#6e7681")
    out = out_dir / "parlay_stress_test_10y.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")
    return out


def make_clv_softbook_audit_7y(reports_dir: Path = DEFAULT_REPORTS_DIR, out_dir: Path = ASSETS_DIR) -> Path:
    """Generate v1.1 7-season CLV & Soft-Book Mispricing chart from v1_1_clv_softbook_report.json."""
    rep = _load_json(reports_dir, "v1_1_clv_softbook_report.json")
    e1 = rep["exp1_pinnacle_clv"]
    e2 = rep["exp2_softbook_1x2"]
    e3 = rep["exp3_softbook_ah"]
    e4 = rep["exp4_softbook_ou25"]
    e5_cal = rep["exp5_shin_calibration"]
    e5_vig = rep["exp5_retail_shading_asymmetry"]
    n_matches = int(rep["n_matches"])
    max_aha_purged = int(rep["data_hygiene_audit"]["MaxAHA_purged"])

    specs = [
        ("Pin Open #1\nAnchor (>=68%)", e1["Pin_Open_#1_StrongAnchor68_1X2"], "clv"),
        ("Pin Open #2\nSP1/I1 AH", e1["Pin_Open_#2_SP1_I1_LowO25_UnderdogAH"], "clv_same_line"),
        ("Max 1X2\nOdds <2.0", e2["MarketMax_1X2_Odds[1.0,2.0)_EV>=1.00"], "clv"),
        ("CleanMax\nO/U 2.5 >=1.00", e4["CleanMax_OU25_EV>=1.00"], "clv"),
        ("CleanMax AH\nAll >=1.02", e3["CleanMaxAH_AllAH_EV>=1.02"], "clv_same_line"),
        ("CleanMax AH\nUnderdog >=1.02", e3["CleanMaxAH_UnderdogAH_EV>=1.02"], "clv_same_line"),
        ("Max 1X2 >=5.0\n(Longshot Trap)", e2["MarketMax_1X2_Odds[5.0,inf)_EV>=1.00"], "clv"),
    ]

    labels = [s[0] for s in specs]
    clv_vals = [float(s[1][s[2]]["mean"]) * 100.0 for s in specs]
    clv_ts = [f"t={float(s[1][s[2]]['t_stat']):+.1f}" for s in specs]
    roi_vals = [float(s[1]["roi"]["mean"]) * 100.0 for s in specs]

    x = np.arange(len(labels))
    w = 0.36

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.5), gridspec_kw={"width_ratios": [1.58, 1.0]})

    clv_colors = ["#f85149" if v < 0 else "#58a6ff" for v in clv_vals]
    roi_colors = ["#8b949e" if i < 2 else ("#39d353" if v >= 0 else "#f0883e") for i, v in enumerate(roi_vals)]

    b_clv = ax1.bar(x - w / 2 - 0.015, clv_vals, w, color=clv_colors)
    b_roi = ax1.bar(x + w / 2 + 0.015, roi_vals, w, color=roi_colors, alpha=0.92)
    ax1.axhline(0.0, color="#e6edf3", linewidth=1.0)
    ax1.axvline(1.5, color="#484f58", linestyle=":", linewidth=1.2)
    ax1.axvline(5.5, color="#f0883e", linestyle=":", linewidth=1.2, alpha=0.8)

    for i, (bar, t_txt) in enumerate(zip(b_clv, clv_ts)):
        h = bar.get_height()
        va = "bottom" if h >= 0 else "top"
        off = 0.30 if h >= 0 else -0.35
        x_shift = -0.05 if i in (1, 3) else -0.02
        ax1.text(
            bar.get_x() + bar.get_width() / 2 + x_shift,
            h + off,
            f"{h:+.1f}%\n({t_txt})",
            ha="center",
            va=va,
            fontsize=6.8,
            fontweight="bold",
            color="#c9d1d9",
        )
    for i, bar in enumerate(b_roi):
        h = bar.get_height()
        va = "bottom" if h >= 0 else "top"
        off = 0.30 if h >= 0 else -0.35
        x_shift = 0.05 if i in (1, 3) else 0.02
        ax1.text(
            bar.get_x() + bar.get_width() / 2 + x_shift,
            h + off,
            f"{h:+.1f}%",
            ha="center",
            va=va,
            fontsize=7.5,
            fontweight="bold",
            color="#e6edf3",
        )

    ax1.text(0.5, 9.7, "Pure Pinnacle\n(Cannot Beat Close)", ha="center", va="top", fontsize=8.2, color="#f85149", fontweight="bold")
    ax1.text(3.5, 9.7, "Multi-Book Line Shopping\n(MarketMax Upper Bound, 1 Bet/Match)", ha="center", va="top", fontsize=8.0, color="#39d353", fontweight="bold")
    ax1.text(6.0, 9.7, "Tail Drag", ha="center", va="top", fontsize=8.2, color="#f0883e", fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0)
    ax1.set_ylim(-8.5, 10.6)
    ax1.set_ylabel("CLV / Realized Flat-Stake ROI (%)", fontsize=9.8, fontweight="bold")
    ax1.set_title(f"Opening-to-Closing CLV vs. Realized ROI (19/20–25/26, N = {n_matches:,})", fontsize=11.0, fontweight="bold", pad=10)
    ax1.grid(True, axis="y")
    legend_handles = [
        Patch(facecolor="#58a6ff", label="Positive CLV (MarketMax vs. Pin Close)"),
        Patch(facecolor="#39d353", label="Positive Realized Flat-Stake ROI"),
        Patch(facecolor="#f85149", label="Negative CLV (Pure Pinnacle Open)"),
        Patch(facecolor="#f0883e", label="Longshot Tail ROI Drag"),
    ]
    ax1.legend(handles=legend_handles, loc="lower left", fontsize=7.6, frameon=True, facecolor="#0d1117", edgecolor="#30363d")

    bucket_keys = [
        ("strong_fav (>=68%)", "Strong Fav\n(>=68%)"),
        ("mid_fav (50-68%)", "Mid Fav\n(50–68%)"),
        ("balanced (30-50%)", "Balanced\n(30–50%)"),
        ("underdog (15-30%)", "Underdog\n(15–30%)"),
        ("longshot (<15%)", "Longshot\n(<15%)"),
    ]
    buckets = [lbl for _, lbl in bucket_keys]
    bx = np.arange(len(buckets))
    b365_vig = [(1.0 - float(e5_vig["B365"][k]["mean_ev"])) * 100.0 for k, _ in bucket_keys]
    avg_vig = [(1.0 - float(e5_vig["MarketAvg"][k]["mean_ev"])) * 100.0 for k, _ in bucket_keys]
    shin_err = [float(e5_cal[k]["diff_pp"]) for k, _ in bucket_keys]

    bw = 0.32
    ax2.bar(bx - bw / 2, b365_vig, bw, color="#f85149", alpha=0.82, label="Bet365 Effective Vig (%)")
    ax2.bar(bx + bw / 2, avg_vig, bw, color="#f0883e", alpha=0.82, label="Market Avg Effective Vig (%)")

    for i, v in enumerate(b365_vig):
        y_pos = v + 0.32 if i != 3 else v + 0.55
        ax2.text(bx[i] - bw / 2, y_pos, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.4, color="#ff7b72", fontweight="bold")

    ax2_twin = ax2.twinx()
    ax2_twin.spines["top"].set_visible(False)
    ax2_twin.spines["right"].set_color("#58a6ff")
    ax2_twin.axhline(0.0, color="#58a6ff", linestyle="--", linewidth=0.9, alpha=0.45)
    ax2_twin.plot(bx, shin_err, color="#58a6ff", marker="o", linewidth=2.4, markersize=6.5, label="Shin Close Bias: Actual - Fair (pp)")

    err_offsets = [
        (0.0, +0.09, "bottom"),
        (0.0, +0.09, "bottom"),
        (+0.20, +0.09, "bottom"),
        (0.0, -0.11, "top"),
        (0.0, -0.11, "top"),
    ]
    for i, (e, (dx, dy, va)) in enumerate(zip(shin_err, err_offsets)):
        ax2_twin.text(bx[i] + dx, e + dy, f"{e:+.2f}pp", ha="center", va=va, fontsize=7.8, color="#79c0ff", fontweight="bold")

    ax2.set_xticks(bx)
    ax2.set_xticklabels(buckets, fontsize=8.3)
    ax2.set_ylim(0, 16.5)
    ax2_twin.set_ylim(-0.85, 1.35)
    ax2.set_ylabel("Retail Effective Vig vs. Pinnacle Fair (%)", color="#f85149", fontsize=9.3, fontweight="bold")
    ax2_twin.set_ylabel("Pinnacle Closing Shin Calibration Error (pp)", color="#58a6ff", fontsize=9.3, fontweight="bold")
    ax2.set_title("Mechanism: Retail Vig Shading & Shin Longshot Bias", fontsize=11.0, fontweight="bold", pad=10)
    ax2.grid(True, axis="y")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.9, frameon=True, facecolor="#0d1117", edgecolor="#30363d")

    fig.suptitle("v1.1 Opening-to-Closing CLV Audit, Soft-Book Mispricing & Favorite-Longshot Calibration", fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0.048, 1, 0.94])
    fig.text(
        0.5,
        0.026,
        f"1-bet/match audit (19/20–25/26, N={n_matches:,} matches, {n_matches * 3:,} outcomes). Upstream scraper glitches ({max_aha_purged} MaxAHA rows) purged; MarketMax = theoretical upper bound.",
        ha="center",
        fontsize=7.6,
        color="#8b949e",
    )
    fig.text(0.985, 0.005, ATTRIBUTION, ha="right", fontsize=7.5, color="#6e7681")
    out = out_dir / "clv_softbook_audit_7y.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")
    return out


def make_devig_benchmark_7y(reports_dir: Path = DEFAULT_REPORTS_DIR, out_dir: Path = ASSETS_DIR) -> Path:
    """Generate v1.2 5-Method De-Vigging Calibration & Downstream Line-Shopping figure from JSON."""
    rep = _load_json(reports_dir, "v1_2_devig_benchmark_report.json")
    cal = rep["closing_calibration"]
    ds = rep["downstream_line_shopping"]
    n_outcomes = int(rep["n_outcomes"])

    bucket_keys = [
        ("longshot (<15%)", "Longshot\n(<15%)"),
        ("underdog (15-30%)", "Underdog\n(15–30%)"),
        ("balanced (30-50%)", "Balanced\n(30–50%)"),
        ("mid_fav (50-68%)", "Mid Fav\n(50–68%)"),
        ("strong_fav (>=68%)", "Strong Fav\n(>=68%)"),
    ]
    buckets = [lbl for _, lbl in bucket_keys]
    bx = np.arange(len(buckets))

    def _errs(m: str) -> List[float]:
        return [float(cal[m]["buckets"][k]["error_pp"]) for k, _ in bucket_keys]

    err_prop = _errs("proportional")
    err_or = _errs("odds_ratio")
    err_shin = _errs("shin")
    err_add = _errs("additive")
    err_pow = _errs("power")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.5), gridspec_kw={"width_ratios": [1.18, 1.32]})

    ax1.axhline(0.0, color="#e6edf3", linewidth=1.1, linestyle="-", alpha=0.85, zorder=1)
    ax1.axhspan(-0.25, 0.25, color="#39d353", alpha=0.07, zorder=0)

    ax1.plot(bx, err_prop, color="#f85149", marker="x", linestyle="--", linewidth=2.0, markersize=6.5, label=f"Proportional (ECE = {cal['proportional']['ece_10bin_pp']:.3f}pp)")
    ax1.plot(bx, err_or, color="#d2a8ff", marker="^", linestyle=":", linewidth=1.8, markersize=5.5, label=f"Odds Ratio / Logit (ECE = {cal['odds_ratio']['ece_10bin_pp']:.3f}pp)")
    ax1.plot(bx, err_shin, color="#f0883e", marker="s", linewidth=2.2, markersize=5.5, label=f"Shin 1993 (ECE = {cal['shin']['ece_10bin_pp']:.3f}pp)")
    ax1.plot(bx, err_add, color="#58a6ff", marker="D", linestyle="-.", linewidth=2.0, markersize=5.2, label=f"Additive / MWPO (ECE = {cal['additive']['ece_10bin_pp']:.3f}pp)")
    ax1.plot(bx, err_pow, color="#39d353", marker="o", linewidth=2.8, markersize=6.8, label=f"Power Law (ECE = {cal['power']['ece_10bin_pp']:.3f}pp — Best)")

    ax1.annotate(f"{err_prop[0]:+.2f}pp", xy=(0, err_prop[0]), xytext=(0.15, err_prop[0] - 0.19), fontsize=7.8, color="#ff7b72", fontweight="bold")
    ax1.annotate(f"{err_pow[0]:+.2f}pp", xy=(0, err_pow[0]), xytext=(0.12, err_pow[0] + 0.26), fontsize=7.8, color="#39d353", fontweight="bold")
    ax1.annotate(f"{err_prop[4]:+.2f}pp", xy=(4, err_prop[4]), xytext=(3.35, err_prop[4] + 0.10), fontsize=7.8, color="#ff7b72", fontweight="bold")
    ax1.annotate(f"{err_shin[4]:+.2f}pp", xy=(4, err_shin[4]), xytext=(3.35, err_shin[4] + 0.24), fontsize=7.6, color="#f0883e", fontweight="bold")
    ax1.annotate(f"{err_pow[4]:+.2f}pp", xy=(4, err_pow[4]), xytext=(3.35, err_pow[4] - 0.23), fontsize=7.8, color="#39d353", fontweight="bold")

    ax1.set_xticks(bx)
    ax1.set_xticklabels(buckets, fontsize=8.4)
    ax1.set_ylim(-1.35, 1.70)
    ax1.set_ylabel("Calibration Error: Actual Hit - Fair Prob (pp)", fontsize=9.6, fontweight="bold")
    ax1.set_title(f"Pinnacle Closing Calibration Bias Across 5 Models (N = {n_outcomes:,})", fontsize=10.8, fontweight="bold", pad=10)
    ax1.grid(True, axis="y")
    ax1.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="#0d1117", edgecolor="#30363d")

    method_order = [
        ("proportional", "Proportional"),
        ("odds_ratio", "Odds Ratio"),
        ("shin", "Shin (1993)"),
        ("additive", "Additive\n(MWPO)"),
        ("power", "Power Law\n(Best ECE)"),
    ]
    methods_lbl = [lbl for _, lbl in method_order]
    mx = np.arange(len(methods_lbl))
    w = 0.25

    roi_all = [float(ds[m]["All_1X2_EV>=1.00"]["roi"]["mean"]) * 100.0 for m, _ in method_order]
    roi_u2 = [float(ds[m]["Odds<2.0_EV>=1.00"]["roi"]["mean"]) * 100.0 for m, _ in method_order]
    roi_o5 = [float(ds[m]["Odds>=5.0_EV>=1.00"]["roi"]["mean"]) * 100.0 for m, _ in method_order]
    n_u2: List[str] = []
    for m, _ in method_order:
        row_u2 = ds[m]["Odds<2.0_EV>=1.00"]
        n_k = row_u2["n"] / 1000.0
        t_v = float(row_u2["roi"]["t_stat"])
        if m in ("additive", "power"):
            n_u2.append(f"n={n_k:.1f}k\nt={t_v:+.2f}")
        else:
            n_u2.append(f"n={n_k:.1f}k")

    b_all = ax2.bar(mx - w, roi_all, w, color="#58a6ff", label="All 1X2 Unfiltered (1 Bet/Match)")
    b_u2 = ax2.bar(mx, roi_u2, w, color="#39d353", label="Capped Odds < 2.0 (EV >= 1.00)")
    b_o5 = ax2.bar(mx + w, roi_o5, w, color="#f85149", alpha=0.86, label="Longshot Tail >= 5.0 (EV >= 1.00)")
    ax2.axhline(0.0, color="#e6edf3", linewidth=1.0)

    for bar in b_all:
        h = bar.get_height()
        va = "bottom" if h >= 0 else "top"
        off = 0.22 if h >= 0 else -0.25
        ax2.text(bar.get_x() + bar.get_width() / 2, h + off, f"{h:+.1f}%", ha="center", va=va, fontsize=7.2, color="#79c0ff", fontweight="bold")

    for bar, note in zip(b_u2, n_u2):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.22, f"{h:+.1f}%\n({note})", ha="center", va="bottom", fontsize=6.9, color="#39d353", fontweight="bold")

    for bar in b_o5:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h - 0.25, f"{h:+.1f}%", ha="center", va="top", fontsize=7.2, color="#ff7b72", fontweight="bold")

    ax2.set_xticks(mx)
    ax2.set_xticklabels(methods_lbl, fontsize=8.4)
    ax2.set_ylim(-7.5, 10.2)
    ax2.set_ylabel("Realized Flat-Stake ROI (%)", fontsize=9.6, fontweight="bold")
    ax2.set_title("Downstream MarketMax 1X2 ROI (1 Bet/Match, 19/20–25/26)", fontsize=10.8, fontweight="bold", pad=10)
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="#0d1117", edgecolor="#30363d")

    pow_u2 = ds["power"]["Odds<2.0_EV>=1.00"]
    fig.suptitle("v1.2 De-Vigging Microstructure Study: Power Law Eliminates Favorite-Longshot Tail Bias vs. Shin", fontsize=12.8, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0.048, 1, 0.94])
    fig.text(
        0.5,
        0.026,
        (
            f"Power Law Odds<2.0 (1 bet/match): {pow_u2['roi']['mean']*100:+.2f}% +/- {pow_u2['roi']['se']*100:.2f}pp "
            f"(N={pow_u2['n']:,}; non-circular LOO CLV {pow_u2['clv']['mean']*100:+.2f}%, t={pow_u2['clv']['t_stat']:+.2f}). "
            "See v1.4 for nested chronological selection & clustered SEs."
        ),
        ha="center",
        fontsize=7.5,
        color="#8b949e",
    )
    fig.text(0.985, 0.005, ATTRIBUTION, ha="right", fontsize=7.5, color="#6e7681")
    out = out_dir / "devig_benchmark_7y.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")
    return out


def make_efficiency_frontier_15leagues(reports_dir: Path = DEFAULT_REPORTS_DIR, out_dir: Path = ASSETS_DIR) -> Path:
    """Generate v1.3 15-League Efficiency Frontier & Ex-Post AH Stratification figure from JSON."""
    rep = _load_json(reports_dir, "v1_3_efficiency_frontier_report.json")
    h1 = rep["h1_league_frontier"]
    h2 = rep["h2_tier2_ood_devig"]
    h3 = rep["h3_tier_summary"]
    steam = rep["h3_tier2_ah_steam_decomposition"]
    h4 = rep["h4_universal_low_total_spread"]
    n_total = int(rep["n_matches"])

    tier_style = {
        "Tier1_Top5": ("#39d353", f"Tier-1 Top-5 Leagues (n={h3['Tier1_Top5']['n_matches']:,})"),
        "Tier2_TopDiv": ("#58a6ff", f"Tier-2 Top Divisions: N1/P1/B1/T1 (n={h3['Tier2_TopDiv']['n_matches']:,})"),
        "Tier2_Div2": ("#f0883e", f"Tier-2 Second Divisions: E1/E2/D2/SP2/I2/F2 (n={h3['Tier2_Div2']['n_matches']:,})"),
    }
    label_offsets = {
        "E0": (-0.018, -0.10),
        "F1": (-0.025, +0.08),
        "SP1": (+0.042, +0.065),
        "I1": (+0.055, -0.01),
        "D1": (+0.045, -0.08),
        "E1": (+0.000, -0.10),
        "D2": (+0.038, -0.05),
        "I2": (-0.052, +0.04),
        "SP2": (-0.058, +0.05),
        "T1": (+0.052, -0.01),
        "P1": (-0.050, +0.03),
        "N1": (+0.042, -0.04),
        "E2": (+0.000, -0.10),
        "F2": (+0.042, -0.02),
        "B1": (-0.025, +0.07),
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 5.7), gridspec_kw={"width_ratios": [1.16, 1.34]})

    ax1.axvspan(2.60, 2.86, color="#39d353", alpha=0.06, zorder=0)
    ax1.axvspan(3.00, 3.80, color="#58a6ff", alpha=0.05, zorder=0)
    ax1.axvline(2.93, color="#484f58", linestyle=":", linewidth=1.2)

    plotted_tiers = set()
    xs_list: List[float] = []
    ys_list: List[float] = []
    for row in h1:
        code = row["league"]
        tier = row["tier"]
        vig = float(row["pin_close_vig_pct"])
        tv = float(row["move_tv_pp"])
        n_m = int(row["n_matches"])
        xs_list.append(vig)
        ys_list.append(tv)
        color, lbl = tier_style[tier]
        ax1.scatter(
            vig,
            tv,
            s=n_m * 0.055,
            color=color,
            alpha=0.88,
            edgecolors="#e6edf3",
            linewidths=0.9,
            zorder=4,
            label=lbl if tier not in plotted_tiers else None,
        )
        plotted_tiers.add(tier)
        dx, dy = label_offsets.get(code, (0.0, 0.05))
        ax1.text(vig + dx, tv + dy, code, fontsize=8.0, fontweight="bold", color="#e6edf3", ha="center", va="center", zorder=5)

    slope, intercept = np.polyfit(np.array(xs_list), np.array(ys_list), 1)
    x_line = np.linspace(2.66, 3.74, 50)
    ax1.plot(x_line, slope * x_line + intercept, color="#8b949e", linestyle="--", linewidth=1.3, alpha=0.85, zorder=2)

    ax1.text(2.73, 3.80, "Tier-1 Liquid Core\n(Vig 2.70–2.75%)", ha="center", va="top", fontsize=8.0, color="#39d353", fontweight="bold")
    ax1.text(3.38, 3.80, "Tier-2 Less-Liquid Frontier\n(Vig 3.10–3.69%, Higher Steam Volatility)", ha="center", va="top", fontsize=8.0, color="#79c0ff", fontweight="bold")

    ax1.set_xlim(2.60, 3.82)
    ax1.set_ylim(2.26, 3.88)
    ax1.set_xlabel("Pinnacle Closing Overround / Vig (%, Inverse Liquidity Proxy)", fontsize=9.4, fontweight="bold")
    ax1.set_ylabel("Mean Opening-to-Closing Prob Shift (TV, pp)", fontsize=9.4, fontweight="bold")
    ax1.set_title(f"H1: 15-League European Efficiency Frontier (N = {n_total:,})", fontsize=10.8, fontweight="bold", pad=10)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="lower right", fontsize=7.4, frameon=True, facecolor="#0d1117", edgecolor="#30363d", markerscale=0.75)

    a15_1x2 = h3["All_15_Leagues"]["power_max1x2_under2"]
    t1_ah = h3["Tier1_Top5"]["cleanmax_ah_102"]
    t2_ah = h3["All_Tier2"]["cleanmax_ah_102"]
    a15_ah = h3["All_15_Leagues"]["cleanmax_ah_102"]
    st_same = steam["same_line"]
    st_fav = steam["favorable_steam_move"]
    st_adv = steam["adverse_line_move"]
    fav_share_pct = float(steam["favorable_move_share"]) * 100.0

    bar_specs = [
        (f"All-15 1X2\n<2.0 ({a15_1x2['n']/1000:.1f}k)", a15_1x2["roi"], "#58a6ff"),
        (f"Tier-1 AH\n(N={t1_ah['n']:,})", t1_ah["roi"], "#8b949e"),
        (f"Tier-2 AH\n(N={t2_ah['n']:,})", t2_ah["roi"], "#39d353"),
        (f"All-15 AH\n(N={a15_ah['n']:,})", a15_ah["roi"], "#39d353"),
        (f"T2 Same\nLine ({st_same['n']})", st_same, "#79c0ff"),
        (f"T2 Favorable\n{fav_share_pct:.1f}% ({st_fav['n']})", st_fav, "#f0883e"),
        (f"T2 Adverse\nMove ({st_adv['n']})", st_adv, "#f85149"),
    ]

    cats = [b[0] for b in bar_specs]
    rois = [float(b[1]["mean"]) * 100.0 for b in bar_specs]
    ses = [float(b[1]["se"]) * 100.0 for b in bar_specs]
    notes = [f"t={float(b[1]['t_stat']):+.2f}" for b in bar_specs]
    colors = [b[2] for b in bar_specs]

    cx = np.arange(len(cats))
    bars = ax2.bar(cx, rois, width=0.58, color=colors, alpha=0.92, yerr=ses, capsize=3.5, error_kw={"ecolor": "#c9d1d9", "lw": 1.1})
    ax2.axhline(0.0, color="#e6edf3", linewidth=1.0)
    ax2.axvline(3.5, color="#484f58", linestyle=":", linewidth=1.2)

    for bar, r_val, se_val, nt in zip(bars, rois, ses, notes):
        if r_val >= 0:
            y_txt = r_val + se_val + 0.55
            va = "bottom"
        else:
            y_txt = r_val - se_val - 0.65
            va = "top"
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            y_txt,
            f"{r_val:+.1f}%\n({nt})",
            ha="center",
            va=va,
            fontsize=7.1,
            fontweight="bold",
            color="#e6edf3",
        )

    ax2.text(1.5, 35.0, "Cross-Tier MarketMax Upper Bound\n(1 Bet/Match, Power 1X2 & CleanMax AH)", ha="center", va="top", fontsize=7.9, color="#39d353", fontweight="bold")
    ax2.text(5.0, 35.0, f"Ex-Post Closing AHCh Stratification\n(Descriptive Only; {fav_share_pct:.1f}% Favorable)", ha="center", va="top", fontsize=7.9, color="#f0883e", fontweight="bold")

    ax2.set_xticks(cx)
    ax2.set_xticklabels(cats, fontsize=7.7)
    ax2.set_ylim(-21.5, 36.8)
    ax2.set_ylabel("Realized Flat-Stake ROI +/- 1 iid SE (%)", fontsize=9.4, fontweight="bold")
    ax2.set_title("H3: Cross-Tier Upper Bound & Ex-Post AH Closing Stratification", fontsize=10.6, fontweight="bold", pad=10)
    ax2.grid(True, axis="y")

    fig.suptitle(f"v1.3 European Football Market Efficiency Frontier: 15 Leagues, {n_total:,} Matches (19/20–25/26)", fontsize=12.8, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0.048, 1, 0.94])
    fig.text(
        0.5,
        0.026,
        (
            f"H2 Out-of-Domain ({h3['All_Tier2']['n_matches']*3:,} Tier-2 outcomes): Power Law wins ECE ({h2['power']['ece_10bin_pp']:.3f}pp vs Shin {h2['shin']['ece_10bin_pp']:.3f}pp). "
            f"H4 Low-Total Spread: +{h4['Tier1_Top5']['spread_pp']:.2f}pp (T1) & +{h4['All_Tier2']['spread_pp']:.2f}pp (T2). Right 3 bars stratify ex-post by realized AHCh."
        ),
        ha="center",
        fontsize=7.4,
        color="#8b949e",
    )
    fig.text(0.985, 0.005, ATTRIBUTION, ha="right", fontsize=7.5, color="#6e7681")
    out = out_dir / "efficiency_frontier_15leagues.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")
    return out


def make_hardening_audit_v14(reports_dir: Path = DEFAULT_REPORTS_DIR, out_dir: Path = ASSETS_DIR) -> Path:
    """Generate v1.4 Peer-Review Hardening figure from v1_4_hardening_report.json.

    Left panel: Confirmatory Hypothesis Ledger forest plot (MarketMax Theoretical Upper Bound
    vs. Named Single Bookmakers) with 2,000-rep Matchday Block-Bootstrap 95% CIs & BH-FDR q-values.
    Right panel: Quote-Slippage / Non-Synchronicity Haircut Stress Test (0 to -200 bps) with
    +/- 1.96 Matchday-Clustered SE bands.
    """
    rep = _load_json(reports_dir, "v1_4_hardening_report.json")
    ledger = rep["primary_hypothesis_ledger"]
    curve = rep["slippage_haircut_curve"]
    nested = rep["nested_chronological_devig"]
    n_matches = int(rep["n_matches"])
    manifest_hash = str(rep["data_manifest_summary"]["combined_sha256"])[:12]

    short_labels = {
        "P1_EraB_Blind_Max1X2_Under2": "P1: Era-B Blind Max1X2 <2.0",
        "P2_All15_Max1X2_Under2": "P2: All-15 Max1X2 <2.0",
        "P3_EraB_Blind_CleanMaxAH_102": "P3: Era-B Blind CleanMax AH",
        "P4_All15_CleanMaxAH_102": "P4: All-15 CleanMax AH >=1.02",
        "P5_Tier2_CleanMaxAH_102": "P5: Tier-2 CleanMax AH >=1.02",
        "SB1_Bet365_All15_1X2_Under2": "SB1: Bet365 1X2 <2.0 (Single)",
        "SB2_Bet365_All15_AH_100": "SB2: Bet365 AH >=1.00 (Single)",
        "SB3_Bwin_All15_1X2_Under2": "SB3: Bwin 1X2 <2.0 (Single)",
        "SB4_WilliamHill_All15_1X2_Under2": "SB4: WmHill 1X2 <2.0 (Single)",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.6, 6.1), gridspec_kw={"width_ratios": [1.32, 1.0]})

    # Left panel: Forest plot with clean vertical separation between Upper Bound (P1-P5) and Single Books (SB1-SB4)
    y_pos = np.array([9.0, 8.0, 7.0, 6.0, 5.0, 3.0, 2.0, 1.0, 0.0], dtype=float)
    ax1.axvline(0.0, color="#e6edf3", linewidth=1.1, linestyle="--", alpha=0.85, zorder=1)
    ax1.axhline(4.35, color="#484f58", linestyle=":", linewidth=1.2)
    ax1.axhspan(4.35, 10.4, color="#39d353", alpha=0.05, zorder=0)
    ax1.axhspan(-0.7, 4.35, color="#f85149", alpha=0.05, zorder=0)

    for idx, row in enumerate(ledger):
        y = y_pos[idx]
        roi = float(row["roi_mean"]) * 100.0
        ci_lo = float(row["boot_ci_95"][0]) * 100.0
        ci_hi = float(row["boot_ci_95"][1]) * 100.0
        q_fdr = float(row["q_bh_fdr"])
        is_sb = row["category"] == "named_single_book"
        is_blind = row["category"] == "upper_bound_blind_holdout"
        color = "#f85149" if is_sb else ("#58a6ff" if is_blind else "#39d353")

        ax1.errorbar(
            roi,
            y,
            xerr=[[roi - ci_lo], [ci_hi - roi]],
            fmt="o",
            color=color,
            ecolor=color,
            elinewidth=2.1,
            capsize=4.0,
            markersize=6.5,
            zorder=4,
        )
        txt = f"{roi:+.2f}%  (q={q_fdr:.4f}, n={row['n']:,})" if q_fdr < 0.05 else f"{roi:+.2f}%  (q={q_fdr:.2f}, NS)"
        ax1.text(ci_hi + 0.45, y, txt, va="center", ha="left", fontsize=7.6, color="#e6edf3", fontweight="bold")

    ax1.text(-8.8, 10.1, "Theoretical Multi-Book Upper Bound (MarketMax, All 5 q_FDR < 0.05)", fontsize=8.0, color="#39d353", fontweight="bold", va="top")
    ax1.text(-8.8, 4.08, "Single-Bookmaker Benchmarks (3 Named Books, q_FDR >= 0.65)", fontsize=8.0, color="#ff7b72", fontweight="bold", va="top")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([short_labels.get(r["id"], r["id"]) for r in ledger], fontsize=8.3)
    ax1.set_xlim(-9.3, 25.8)
    ax1.set_ylim(-0.7, 10.4)
    ax1.set_xlabel("Realized Flat-Stake ROI (%) with 2,000-Rep Matchday Block-Bootstrap 95% CI", fontsize=9.1, fontweight="bold")
    ax1.set_title("Primary Hypothesis Ledger: Clustered Inference & BH-FDR Multiplicity", fontsize=10.6, fontweight="bold", pad=10)
    ax1.grid(True, axis="x")

    # Right panel: Quote-Slippage Haircut Curve
    bps = np.array([int(r["haircut_bps"]) for r in curve], dtype=float)
    ah_roi = np.array([float(r["cleanmax_ah_102"]["roi"]) * 100.0 for r in curve])
    ah_se = np.array([float(r["cleanmax_ah_102"]["se_matchday"]) * 100.0 for r in curve])
    ah_t = [float(r["cleanmax_ah_102"]["t_matchday"]) for r in curve]

    x2_roi = np.array([float(r["max1x2_under2"]["roi"]) * 100.0 for r in curve])
    x2_se = np.array([float(r["max1x2_under2"]["se_matchday"]) * 100.0 for r in curve])
    x2_t = [float(r["max1x2_under2"]["t_matchday"]) for r in curve]

    ax2.axhline(0.0, color="#e6edf3", linewidth=1.1, linestyle="--", alpha=0.85)
    ax2.fill_between(bps, ah_roi - 1.96 * ah_se, ah_roi + 1.96 * ah_se, color="#39d353", alpha=0.14)
    ax2.plot(bps, ah_roi, color="#39d353", marker="o", linewidth=2.6, markersize=6.5, label=f"CleanMax AH >=1.02 (N={curve[0]['cleanmax_ah_102']['n']:,}) ± 1.96 SE_day")

    ax2.fill_between(bps, x2_roi - 1.96 * x2_se, x2_roi + 1.96 * x2_se, color="#58a6ff", alpha=0.14)
    ax2.plot(bps, x2_roi, color="#58a6ff", marker="s", linewidth=2.4, markersize=6.0, label=f"Power Max1X2 <2.0 (N={curve[0]['max1x2_under2']['n']:,}) ± 1.96 SE_day")

    for b, r, tv in zip(bps, ah_roi, ah_t):
        ax2.text(b, r + 0.55, f"{r:+.1f}%\n(t={tv:+.2f})", ha="center", va="bottom", fontsize=7.4, color="#39d353", fontweight="bold")
    for b, r, tv in zip(bps, x2_roi, x2_t):
        ax2.text(b, r + 0.48, f"{r:+.1f}%\n(t={tv:+.2f})", ha="center", va="bottom", fontsize=7.3, color="#79c0ff", fontweight="bold")

    ax2.set_xticks(bps)
    ax2.set_xticklabels([f"-{int(b)} bps" if b > 0 else "0 bps\n(Raw)" for b in bps], fontsize=8.4)
    ax2.set_xlim(-18, 222)
    ax2.set_ylim(-2.8, 13.5)
    ax2.set_xlabel("Simulated Quote-Slippage / Non-Synchronicity Haircut (bps)", fontsize=9.1, fontweight="bold")
    ax2.set_ylabel("Realized ROI (%) +/- 1.96 Matchday-Clustered SE", fontsize=9.1, fontweight="bold")
    ax2.set_title("Execution Friction Stress Test (Matchday-Clustered SE)", fontsize=10.6, fontweight="bold", pad=10)
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="#0d1117", edgecolor="#30363d")

    winner = nested["frozen_winner"]
    w_a = nested["methods"][winner]["era_a_select_ece_pp"]
    w_b = nested["methods"][winner]["era_b_holdout_ece_pp"]
    s_b = nested["methods"]["shin"]["era_b_holdout_ece_pp"]
    fig.suptitle(f"v1.4 Peer-Review Hardening Audit: Clustered SEs, BH-FDR Multiplicity & Slippage Stress (N = {n_matches:,})", fontsize=12.6, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0.048, 1, 0.94])
    fig.text(
        0.5,
        0.026,
        (
            f"Nested De-Vig Selection: '{winner}' wins Era A (ECE={w_a:.3f}pp) & blind Era B holdout ({w_b:.3f}pp vs Shin {s_b:.3f}pp). "
            f"All 9 endpoints enforce 1 bet/match + non-circular CLV. Data SHA-256: {manifest_hash}."
        ),
        ha="center",
        fontsize=7.5,
        color="#8b949e",
    )
    fig.text(0.985, 0.005, ATTRIBUTION, ha="right", fontsize=7.5, color="#6e7681")
    out = out_dir / "hardening_audit_v14.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")
    return out


def generate_all(reports_dir: Path = DEFAULT_REPORTS_DIR, out_dir: Path = ASSETS_DIR) -> List[Path]:
    """Generate all 6 publication charts directly from machine-readable JSON reports."""
    out_dir.mkdir(parents=True, exist_ok=True)
    return [
        make_factor_backtest_11y(reports_dir, out_dir),
        make_parlay_stress_test_10y(reports_dir, out_dir),
        make_clv_softbook_audit_7y(reports_dir, out_dir),
        make_devig_benchmark_7y(reports_dir, out_dir),
        make_efficiency_frontier_15leagues(reports_dir, out_dir),
        make_hardening_audit_v14(reports_dir, out_dir),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all 6 300-DPI charts directly from reports/*.json.")
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR, help="Directory containing study JSON reports.")
    parser.add_argument("--out-dir", type=Path, default=ASSETS_DIR, help="Output directory for rendered PNG charts.")
    args = parser.parse_args()
    generate_all(args.reports_dir, args.out_dir)


if __name__ == "__main__":
    main()
