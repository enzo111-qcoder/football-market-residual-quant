#!/usr/bin/env python3
"""Generate publication-grade 300-DPI English charts for GitHub README & STRATEGY.md."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ASSETS_DIR = Path(__file__).resolve().parents[1] / "docs" / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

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
    plt.tight_layout(rect=[0, 0.02, 1, 0.94])
    fig.text(0.5, 0.005, "*26/27 live season (n=608) uses market-average opening lines; 16/17–18/19 CSVs omit Pinnacle O/U 2.5 so #2 & Danger span 8 consecutive seasons (19/20–26/27).", ha="center", fontsize=8, color="#8b949e")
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
    plt.tight_layout(rect=[0, 0.01, 1, 0.94])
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
    plt.tight_layout(rect=[0, 0.02, 1, 0.94])
    fig.text(
        0.5,
        0.005,
        "Zero-leakage opening-line audit (19/20–25/26, N=11,597 matches, 34,791 outcomes). Upstream Football-Data.co.uk scraper glitches (e.g., 37 rows with MaxAHA=22.00) explicitly purged.",
        ha="center",
        fontsize=8,
        color="#8b949e",
    )
    out = ASSETS_DIR / "clv_softbook_audit_7y.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    make_factor_backtest_11y()
    make_parlay_stress_test_10y()
    make_clv_softbook_audit_7y()
