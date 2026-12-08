#!/usr/bin/env python3
"""Generate publication-grade 300-DPI English charts for GitHub README & STRATEGY.md."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ASSETS_DIR = Path(__file__).resolve().parents[1] / "docs" / "assets"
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


def make_factor_backtest_11y() -> None:
    seasons = ["16/17", "17/18", "18/19", "19/20", "20/21", "21/22", "22/23", "23/24", "24/25", "25/26", "26/27*"]
    x = np.arange(len(seasons))

    a1_75 = [84.3, 80.4, 81.9, 78.2, 74.4, 78.9, 80.2, 80.3, 83.1, 86.4, 86.7]
    a1_68 = [79.6, 78.5, 79.3, 75.2, 72.2, 73.5, 74.8, 77.8, 79.5, 79.8, 82.4]
    a2_si = [np.nan, np.nan, np.nan, 71.4, 75.7, 64.9, 74.8, 72.7, 74.2, 74.1, 85.7]
    mid_all = [64.4, 69.5, 70.2, 71.2, 67.0, 68.3, 69.1, 67.8, 68.1, 67.9, 70.5]
    danger = [np.nan, np.nan, np.nan, 66.7, 72.7, 72.7, 60.0, 62.5, 67.4, 43.8, 61.8]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.85, 1.0]})

    # Left panel: 11-season trajectory
    ax1.axvspan(9.5, 10.45, color="#58a6ff", alpha=0.10, zorder=0)
    ax1.axvline(4.5, color="#484f58", linestyle=":", linewidth=1.2)
    ax1.axhline(75.0, color="#30363d", linestyle="-", linewidth=1.0, zorder=1)

    ax1.plot(x, a1_75, color="#58a6ff", marker="o", linewidth=2.2, markersize=5.5, label="#1 Super Anchor (1X2 >= 75%)")
    ax1.plot(x, a1_68, color="#39d353", marker="s", linewidth=2.4, markersize=5.5, label="#1 Strong Anchor (1X2 >= 68%)")
    ax1.plot(x, a2_si, color="#f0883e", marker="D", linewidth=2.8, markersize=6.2, label="#2 SP1/I1 Low-Total Anti-Blowout (<50% O2.5)")
    ax1.plot(x, mid_all, color="#8b949e", marker="^", linestyle="--", linewidth=1.6, markersize=4.5, label="Unfiltered Mid-Fav Anti-Blowout (50–65%)")
    ax1.plot(x, danger, color="#f85149", marker="x", linestyle=":", linewidth=2.1, markersize=6.5, label="High-Total Danger Filter (>=65% O2.5)")

    ax1.text(2.0, 93.8, "Era 1: Historical Out-of-Sample\n(16/17–20/21, n=9,012)", ha="center", va="top", fontsize=8.5, color="#8b949e")
    ax1.text(7.0, 93.8, "Era 2: Recent 5 Seasons\n(21/22–25/26, n=8,056)", ha="center", va="top", fontsize=8.5, color="#8b949e")
    ax1.text(10.0, 93.8, "26/27*\nLive", ha="center", va="top", fontsize=8.5, color="#58a6ff", fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(seasons, fontsize=9)
    ax1.set_ylim(40, 95.5)
    ax1.set_ylabel("Pre-Match Hit Rate (%)", fontsize=10, fontweight="bold")
    ax1.set_title("11-Season Pre-Match Opening-Line Factor Stability (N = 17,676)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.grid(True, axis="y")
    ax1.legend(loc="lower left", fontsize=8.2, frameon=True, facecolor="#0d1117", edgecolor="#30363d")

    # Right panel: 3-Era Grouped Bar Comparison
    eras = ["Era 1\n(16–21)", "Era 2\n(21–26)", "Era 3\n(26/27*)"]
    ex = np.arange(len(eras))
    w = 0.20
    vals_a1 = [77.2, 76.8, 82.4]
    vals_a2 = [73.4, 72.6, 85.7]
    vals_mid = [68.4, 68.3, 70.5]
    vals_dan = [69.2, 63.3, 61.8]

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

    fig.suptitle("Top-5 European Leagues: Market-Implied Factor Backtest (Pinnacle Opening Lines, 0 Leakage)", fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0.045, 1, 0.94])
    fig.text(0.5, 0.024, "*26/27 live season (n=608) uses market-average opening lines; 16/17–18/19 CSVs omit Pinnacle O/U 2.5 so #2 & Danger span 8 consecutive seasons (19/20–26/27).", ha="center", fontsize=7.6, color="#8b949e")
    fig.text(0.985, 0.005, ATTRIBUTION, ha="right", fontsize=7.5, color="#6e7681")
    out = ASSETS_DIR / "factor_backtest_11y.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


def make_parlay_stress_test_10y() -> None:
    portfolios = [
        "P1: #1 + #1\n(Dual Anchors)",
        "P2: #1 + #2\n(Anchor + Anti)",
        "P3: #2 + #2\n(Dual Anti-Blowout)",
        "P4: #2 Unb + #2 Anti\n(3x High-Odds)",
    ]
    x = np.arange(len(portfolios))
    w = 0.26

    roi_pin = [-1.1, +1.5, +2.1, -4.9]
    roi_sel = [-19.8, -12.4, -6.1, -8.8]
    roi_blind = [-19.8, -18.0, -17.7, -23.3]
    streaks = [9, 8, 7, 19]
    win_rates = [60.1, 55.8, 51.6, 30.4]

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

    # Right panel: Win Rate vs Max Consecutive Losing Streak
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
    out = ASSETS_DIR / "parlay_stress_test_10y.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


def make_clv_softbook_audit_7y() -> None:
    """Generate v1.1 7-season CLV & Soft-Book Mispricing + Longshot Calibration figure."""
    from matplotlib.patches import Patch

    labels = [
        "Pin Open #1\nAnchor (>=68%)",
        "Pin Open #2\nSP1/I1 AH",
        "Max 1X2\nOdds <2.0",
        "CleanMax\nO/U 2.5 >=1.00",
        "CleanMax AH\nAll >=1.02",
        "CleanMax AH\nUnderdog >=1.02",
        "Max 1X2 >=5.0\n(Longshot Trap)",
    ]
    clv_vals = [-2.02, -1.43, +0.95, +1.30, +2.41, +3.03, +1.65]
    clv_ts = ["t=-21.6", "t=-6.4", "t=+9.3", "t=+13.7", "t=+7.2", "t=+6.3", "t=+4.5"]
    roi_vals = [-1.75, -2.02, +2.64, +1.17, +4.70, +7.28, -5.75]

    x = np.arange(len(labels))
    w = 0.36

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.5), gridspec_kw={"width_ratios": [1.58, 1.0]})

    # Left panel: Opening-to-Closing CLV vs Realized ROI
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
    ax1.text(3.5, 9.7, "Multi-Book Line Shopping\n(Positive CLV & ROI Across Eras)", ha="center", va="top", fontsize=8.2, color="#39d353", fontweight="bold")
    ax1.text(6.0, 9.7, "Tail Drag", ha="center", va="top", fontsize=8.2, color="#f0883e", fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0)
    ax1.set_ylim(-8.5, 10.6)
    ax1.set_ylabel("CLV / Realized Flat-Stake ROI (%)", fontsize=9.8, fontweight="bold")
    ax1.set_title("Opening-to-Closing CLV vs. Realized ROI (19/20–25/26, N = 11,597)", fontsize=11.0, fontweight="bold", pad=10)
    ax1.grid(True, axis="y")
    legend_handles = [
        Patch(facecolor="#58a6ff", label="Positive CLV (Soft-Book vs. Pin Close)"),
        Patch(facecolor="#39d353", label="Positive Realized Flat-Stake ROI"),
        Patch(facecolor="#f85149", label="Negative CLV (Pure Pinnacle Open)"),
        Patch(facecolor="#f0883e", label="Longshot Tail ROI Drag"),
    ]
    ax1.legend(handles=legend_handles, loc="lower left", fontsize=7.6, frameon=True, facecolor="#0d1117", edgecolor="#30363d")

    # Right panel: Why Longshots Fail (Retail Vig Shading + Shin Calibration Error)
    buckets = ["Strong Fav\n(>=68%)", "Mid Fav\n(50–68%)", "Balanced\n(30–50%)", "Underdog\n(15–30%)", "Longshot\n(<15%)"]
    bx = np.arange(len(buckets))
    b365_vig = [3.12, 3.92, 4.87, 6.26, 13.31]  # (1 - mean_EV) * 100
    avg_vig = [2.46, 2.82, 4.10, 6.12, 12.19]
    shin_err = [+0.56, +0.75, +0.03, -0.19, -0.39]  # Actual Hit - Shin Closing (pp)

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
        "Zero-leakage opening-line audit (19/20–25/26, N=11,597 matches, 34,791 outcomes). Upstream Football-Data.co.uk scraper glitches (e.g., 37 rows with MaxAHA=22.00) explicitly purged.",
        ha="center",
        fontsize=7.6,
        color="#8b949e",
    )
    fig.text(0.985, 0.005, ATTRIBUTION, ha="right", fontsize=7.5, color="#6e7681")
    out = ASSETS_DIR / "clv_softbook_audit_7y.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


def make_devig_benchmark_7y() -> None:
    """Generate v1.2 5-Method De-Vigging Calibration & Downstream Line-Shopping figure."""
    buckets = ["Longshot\n(<15%)", "Underdog\n(15–30%)", "Balanced\n(30–50%)", "Mid Fav\n(50–68%)", "Strong Fav\n(>=68%)"]
    bx = np.arange(len(buckets))

    # Actual Hit - Mean Fair Prob (pp) on N=34,791 Pinnacle closing outcomes (19/20-25/26)
    err_prop = [-0.97, -0.38, +0.17, +1.24, +1.34]
    err_or = [-0.46, -0.23, +0.10, +0.73, +0.66]
    err_shin = [-0.39, -0.19, +0.03, +0.75, +0.56]
    err_add = [-0.14, -0.14, -0.03, +0.63, +0.20]
    err_pow = [-0.20, -0.10, -0.02, +0.57, +0.08]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.5), gridspec_kw={"width_ratios": [1.18, 1.32]})

    # Left panel: Tail-to-Favorite Calibration Error Curves
    ax1.axhline(0.0, color="#e6edf3", linewidth=1.1, linestyle="-", alpha=0.85, zorder=1)
    ax1.axhspan(-0.25, 0.25, color="#39d353", alpha=0.07, zorder=0)

    ax1.plot(bx, err_prop, color="#f85149", marker="x", linestyle="--", linewidth=2.0, markersize=6.5, label="Proportional (ECE = 0.654pp)")
    ax1.plot(bx, err_or, color="#d2a8ff", marker="^", linestyle=":", linewidth=1.8, markersize=5.5, label="Odds Ratio / Logit (ECE = 0.447pp)")
    ax1.plot(bx, err_shin, color="#f0883e", marker="s", linewidth=2.2, markersize=5.5, label="Shin 1993 (ECE = 0.395pp)")
    ax1.plot(bx, err_add, color="#58a6ff", marker="D", linestyle="-.", linewidth=2.0, markersize=5.2, label="Additive / MWPO (ECE = 0.330pp)")
    ax1.plot(bx, err_pow, color="#39d353", marker="o", linewidth=2.8, markersize=6.8, label="Power Law (ECE = 0.318pp — Best)")

    # Clean endpoint callouts (Proportional vs Power)
    ax1.annotate("-0.97pp", xy=(0, -0.97), xytext=(0.15, -1.16), fontsize=7.8, color="#ff7b72", fontweight="bold")
    ax1.annotate("-0.20pp", xy=(0, -0.20), xytext=(0.12, 0.06), fontsize=7.8, color="#39d353", fontweight="bold")
    ax1.annotate("+1.34pp", xy=(4, 1.34), xytext=(3.35, 1.44), fontsize=7.8, color="#ff7b72", fontweight="bold")
    ax1.annotate("+0.56pp", xy=(4, 0.56), xytext=(3.35, 0.80), fontsize=7.6, color="#f0883e", fontweight="bold")
    ax1.annotate("+0.08pp", xy=(4, 0.08), xytext=(3.35, -0.15), fontsize=7.8, color="#39d353", fontweight="bold")

    ax1.set_xticks(bx)
    ax1.set_xticklabels(buckets, fontsize=8.4)
    ax1.set_ylim(-1.35, 1.70)
    ax1.set_ylabel("Calibration Error: Actual Hit - Fair Prob (pp)", fontsize=9.6, fontweight="bold")
    ax1.set_title("Pinnacle Closing Calibration Bias Across 5 Models (N = 34,791)", fontsize=10.8, fontweight="bold", pad=10)
    ax1.grid(True, axis="y")
    ax1.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="#0d1117", edgecolor="#30363d")

    # Right panel: Downstream MarketMax 1X2 Line-Shopping ROI (EV >= 1.00)
    methods_lbl = ["Proportional", "Odds Ratio", "Shin (1993)", "Additive\n(MWPO)", "Power Law\n(Best ECE)"]
    mx = np.arange(len(methods_lbl))
    w = 0.25

    roi_all = [-1.28, -0.50, -1.00, +0.11, +0.52]
    roi_u2 = [+7.32, +2.59, +2.64, +2.46, +2.50]
    roi_o5 = [-3.84, -1.47, -5.75, -4.03, -1.95]
    n_u2 = ["n=1.2k", "n=2.9k", "n=3.1k", "n=3.9k\nt=+2.02", "n=4.1k\nt=+2.12*"]

    b_all = ax2.bar(mx - w, roi_all, w, color="#58a6ff", label="All 1X2 Unfiltered (EV >= 1.00)")
    b_u2 = ax2.bar(mx, roi_u2, w, color="#39d353", label="Capped Odds < 2.0 (EV >= 1.00)")
    b_o5 = ax2.bar(mx + w, roi_o5, w, color="#f85149", alpha=0.86, label="Longshot Tail >= 5.0 (EV >= 1.00)")
    ax2.axhline(0.0, color="#e6edf3", linewidth=1.0)

    for bar in b_all:
        h = bar.get_height()
        va = "bottom" if h >= 0 else "top"
        off = 0.22 if h >= 0 else -0.25
        ax2.text(bar.get_x() + bar.get_width() / 2, h + off, f"{h:+.1f}%", ha="center", va=va, fontsize=7.2, color="#79c0ff", fontweight="bold")

    for i, (bar, note) in enumerate(zip(b_u2, n_u2)):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.22, f"{h:+.1f}%\n({note})", ha="center", va="bottom", fontsize=6.9, color="#39d353", fontweight="bold")

    for bar in b_o5:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h - 0.25, f"{h:+.1f}%", ha="center", va="top", fontsize=7.2, color="#ff7b72", fontweight="bold")

    ax2.set_xticks(mx)
    ax2.set_xticklabels(methods_lbl, fontsize=8.4)
    ax2.set_ylim(-7.5, 10.2)
    ax2.set_ylabel("Realized Flat-Stake ROI (%)", fontsize=9.6, fontweight="bold")
    ax2.set_title("Downstream Soft-Book 1X2 ROI by De-Vigging Anchor (19/20–25/26)", fontsize=10.8, fontweight="bold", pad=10)
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="#0d1117", edgecolor="#30363d")

    fig.suptitle("v1.2 De-Vigging Microstructure Study: Power Law Eliminates Favorite-Longshot Tail Bias vs. Shin", fontsize=12.8, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0.048, 1, 0.94])
    fig.text(
        0.5,
        0.026,
        "*Power Law Odds<2.0 achieves +2.50% +/- 1.18pp ROI (t=+2.12, p=0.034, N=4,137; CLV +1.07%, t=+12.15) and beats Shin on ECE in both Era A (19-22) and Era B (22-26).",
        ha="center",
        fontsize=7.6,
        color="#8b949e",
    )
    fig.text(0.985, 0.005, ATTRIBUTION, ha="right", fontsize=7.5, color="#6e7681")
    out = ASSETS_DIR / "devig_benchmark_7y.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


def make_efficiency_frontier_15leagues() -> None:
    """Generate v1.3 15-League European Market Efficiency Frontier & AH Steam-Move figure."""
    # Exact verified numbers from v1_3_efficiency_frontier_report.json (N=35,916, 19/20-25/26)
    leagues = [
        ("E0", "Tier1", 2.70, 2.58, 2490),
        ("F1", "Tier1", 2.71, 2.89, 2182),
        ("SP1", "Tier1", 2.72, 2.80, 2465),
        ("I1", "Tier1", 2.75, 2.78, 2475),
        ("D1", "Tier1", 2.75, 2.70, 1985),
        ("E1", "Div2", 3.10, 2.46, 3568),
        ("D2", "Div2", 3.16, 2.78, 1919),
        ("I2", "Div2", 3.17, 3.24, 2349),
        ("SP2", "Div2", 3.27, 3.42, 2960),
        ("T1", "TopDiv2", 3.32, 3.51, 2265),
        ("P1", "TopDiv2", 3.32, 3.10, 1986),
        ("N1", "TopDiv2", 3.36, 3.03, 1904),
        ("E2", "Div2", 3.63, 2.73, 3309),
        ("F2", "Div2", 3.65, 3.09, 2194),
        ("B1", "TopDiv2", 3.69, 3.38, 1865),
    ]
    tier_style = {
        "Tier1": ("#39d353", "Tier-1 Top-5 Leagues (n=11,597)"),
        "TopDiv2": ("#58a6ff", "Tier-2 Top Divisions: N1/P1/B1/T1 (n=8,020)"),
        "Div2": ("#f0883e", "Tier-2 Second Divisions: E1/E2/D2/SP2/I2/F2 (n=16,299)"),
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 5.6), gridspec_kw={"width_ratios": [1.18, 1.32]})

    # Left panel: 15-League Efficiency Frontier Scatter (Pin Closing Vig vs Open->Close Move TV)
    ax1.axvspan(2.60, 2.86, color="#39d353", alpha=0.06, zorder=0)
    ax1.axvspan(3.00, 3.80, color="#58a6ff", alpha=0.05, zorder=0)
    ax1.axvline(2.93, color="#484f58", linestyle=":", linewidth=1.2)

    plotted_tiers = set()
    for code, tier, vig, tv, n_m in leagues:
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
        dx, dy = label_offsets[code]
        ax1.text(vig + dx, tv + dy, code, fontsize=8.0, fontweight="bold", color="#e6edf3", ha="center", va="center", zorder=5)

    # Trend line across all 15 leagues
    xs = np.array([x[2] for x in leagues])
    ys = np.array([x[3] for x in leagues])
    slope, intercept = np.polyfit(xs, ys, 1)
    x_line = np.linspace(2.66, 3.74, 50)
    ax1.plot(x_line, slope * x_line + intercept, color="#8b949e", linestyle="--", linewidth=1.3, alpha=0.85, zorder=2)

    ax1.text(2.73, 3.80, "Tier-1 Liquid Core\n(Vig 2.70–2.75%)", ha="center", va="top", fontsize=8.0, color="#39d353", fontweight="bold")
    ax1.text(3.38, 3.80, "Tier-2 Less-Liquid Frontier\n(Vig 3.10–3.69%, Higher Steam Volatility)", ha="center", va="top", fontsize=8.0, color="#79c0ff", fontweight="bold")

    ax1.set_xlim(2.60, 3.82)
    ax1.set_ylim(2.26, 3.88)
    ax1.set_xlabel("Pinnacle Closing Overround / Vig (%, Inverse Liquidity Proxy)", fontsize=9.4, fontweight="bold")
    ax1.set_ylabel("Mean Opening-to-Closing Prob Shift (TV, pp)", fontsize=9.4, fontweight="bold")
    ax1.set_title("H1: 15-League European Efficiency Frontier (N = 35,916)", fontsize=10.8, fontweight="bold", pad=10)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="lower right", fontsize=7.4, frameon=True, facecolor="#0d1117", edgecolor="#30363d", markerscale=0.75)

    # Right panel: Cross-Tier Alpha & Tier-2 AH Steam-Move Mechanism
    cats = [
        "All-15 1X2\n<2.0 (8.4k)",
        "Tier-1 AH\n(N=651)",
        "Tier-2 AH\n(N=1,528)",
        "All-15 AH\n(N=2,179)",
        "T2 Same\nLine (848)",
        "T2 Steam!\n68.4% (465)",
        "T2 Adverse\nMove (215)",
    ]
    rois = [+2.52, +4.70, +8.05, +7.05, +4.96, +21.86, -9.67]
    ses = [0.85, 3.54, 2.28, 1.92, 3.06, 3.96, 6.34]
    notes = ["t=+2.97*", "t=+1.33", "t=+3.53*", "t=+3.68*", "t=+1.62", "t=+5.52*", "t=-1.53"]
    colors = ["#58a6ff", "#8b949e", "#39d353", "#39d353", "#79c0ff", "#f0883e", "#f85149"]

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

    ax2.text(1.5, 35.0, "Cross-Tier Realized Alpha\n(Power 1X2 & CleanMax AH >=1.02)", ha="center", va="top", fontsize=8.0, color="#39d353", fontweight="bold")
    ax2.text(5.0, 35.0, "Tier-2 AH Steam Decomposition\n(68.4% Favorable Line Shifts)", ha="center", va="top", fontsize=8.0, color="#f0883e", fontweight="bold")

    ax2.set_xticks(cx)
    ax2.set_xticklabels(cats, fontsize=7.8)
    ax2.set_ylim(-21.5, 36.8)
    ax2.set_ylabel("Realized Flat-Stake ROI +/- 1 SE (%)", fontsize=9.4, fontweight="bold")
    ax2.set_title("H3: Cross-Tier Multi-Book Alpha & AH Steam-Move Decomposition", fontsize=10.8, fontweight="bold", pad=10)
    ax2.grid(True, axis="y")

    fig.suptitle("v1.3 European Football Market Efficiency Frontier: 15 Leagues, 35,916 Matches (19/20–25/26)", fontsize=12.8, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0.048, 1, 0.94])
    fig.text(
        0.5,
        0.026,
        "*p < 0.005 (two-sided). H2 Out-of-Domain (72,957 Tier-2 outcomes): Power Law wins LL/Brier/ECE (0.417pp vs Shin 0.481pp). H4 Low-Total Spread: +7.02pp (T1) & +7.74pp (T2).",
        ha="center",
        fontsize=7.5,
        color="#8b949e",
    )
    fig.text(0.985, 0.005, ATTRIBUTION, ha="right", fontsize=7.5, color="#6e7681")
    out = ASSETS_DIR / "efficiency_frontier_15leagues.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    make_factor_backtest_11y()
    make_parlay_stress_test_10y()
    make_clv_softbook_audit_7y()
    make_devig_benchmark_7y()
    make_efficiency_frontier_15leagues()
