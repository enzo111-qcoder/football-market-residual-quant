#!/usr/bin/env python3
"""Run v1.3 15-League European Market Efficiency Frontier Study (0 Odds API credits)."""

from __future__ import annotations

import json

from beidan.features.efficiency_frontier import run_efficiency_frontier_study
from beidan.features.loader import default_cache_dir


def main() -> None:
    report = run_efficiency_frontier_study()
    out_path = default_cache_dir() / "v1_3_efficiency_frontier_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"=== v1.3 15-LEAGUE EUROPEAN MARKET EFFICIENCY FRONTIER "
        f"(N={report['n_matches']} matches, {report['n_outcomes']} outcomes, 19/20-25/26) ==="
    )
    print(f"Data Hygiene Purged Glitches: {report['data_hygiene_audit']}")

    print("\n--- H1: 15-LEAGUE EFFICIENCY FRONTIER (Sorted by Pinnacle Closing Overround) ---")
    for r in report["h1_league_frontier"]:
        r1, ah = r["max1x2_under2"], r["cleanmax_ah_102"]
        print(
            f"  {r['league']:3s} ({r['tier']:12s}) | N={r['n_matches']:4d} | "
            f"PinVig={r['pin_close_vig_pct']:.2f}% | MoveTV={r['move_tv_pp']:.2f}pp | "
            f"1X2<2: freq={r['max1x2_under2_freq_pct']:4.1f}% ROI={r1['roi']['mean']:+5.2%} | "
            f"AH1.02: freq={r['cleanmax_ah_102_freq_pct']:4.1f}% ROI={ah['roi']['mean']:+6.2%}"
        )

    print("\n--- H2: OUT-OF-DOMAIN 5-METHOD DE-VIGGING ON ALL TIER-2 (72,957 outcomes) ---")
    for m, cal in report["h2_tier2_ood_devig"].items():
        errs = " / ".join(f"{b['error_pp']:+.2f}pp" for b in cal["buckets"].values())
        print(
            f"  {m:14s} | LL={cal['log_loss']:.5f} | Brier={cal['brier_score']:.5f} | "
            f"ECE={cal['ece_10bin_pp']:.3f}pp | Tail->Fav: {errs}"
        )

    print("\n--- H3: CROSS-TIER SOFT-BOOK ALPHA SUMMARY ---")
    for tname, sub in report["h3_tier_summary"].items():
        print(
            f"  [{tname}, matches={sub['n_matches']}, PinVig={sub['pin_close_vig_pct']:.2f}%, "
            f"MoveTV={sub['move_tv_pp']:.2f}pp]"
        )
        for key, is_ah in (
            ("power_max1x2_under2", False),
            ("cleanmax_ah_102", True),
            ("cleanmax_ou25_100", False),
        ):
            r = sub[key]
            clv = r["clv_same_line"] if is_ah else r["clv"]
            roi = r["roi"]
            print(
                f"    {key:22s} | N={r['n']:5d} | CLV={clv['mean']:+.2%} (t={clv['t_stat']:+6.2f}) | "
                f"ROI={roi['mean']:+.2%} ± {roi['se']*100:.2f}pp (t={roi['t_stat']:+5.2f}, p={roi['p_value']:.4f})"
            )

    steam = report["h3_tier2_ah_steam_decomposition"]
    print("\n--- H3B: TIER-2 AH (EV>=1.02) STEAM-MOVE DECOMPOSITION ---")
    print(f"  Favorable-vs-Adverse Closing Line Shift Share: {steam['favorable_move_share']:.1%}")
    for key in ("same_line", "favorable_steam_move", "adverse_line_move"):
        s = steam[key]
        print(
            f"  {key:24s} | N={s['n']:4d} | ROI={s['mean']:+.2%} ± {s['se']*100:.2f}pp "
            f"(t={s['t_stat']:+5.2f}, p={s['p_value']:.4f})"
        )

    print("\n--- H4: UNIVERSAL LOW-TOTAL ANTI-BLOWOUT SPREAD IN [52%, 62%] ---")
    for label, s in report["h4_universal_low_total_spread"].items():
        print(
            f"  {label:16s} | Low(<50%)={s['low_total_anti_rate']:.1%} (n={s['low_total_n']:4d}) vs "
            f"High(>=58%)={s['high_total_anti_rate']:.1%} (n={s['high_total_n']:4d}) | Spread={s['spread_pp']:+.2f}pp"
        )

    print(f"\nSaved full JSON report to: {out_path}")


if __name__ == "__main__":
    main()
