#!/usr/bin/env python3
"""Run v1.1 Opening-to-Closing CLV Audit & Soft-Book Mispricing Study (0 Odds API credits)."""

from __future__ import annotations

import json

from beidan.features.clv_audit import run_full_clv_study
from beidan.features.loader import default_cache_dir


def _fmt_row(name: str, r: dict, is_ah: bool = False) -> str:
    clv = r["clv_same_line"] if is_ah else r["clv"]
    roi = r["roi"]
    beat = r["favorable_close_rate"] if is_ah else r["clv_beat_rate"]
    return (
        f"  {name:44s} | N={r['n']:5d} | AvgO={r['avg_odds']:.2f} | "
        f"CLV={clv['mean']:+.2%} (t={clv['t_stat']:+5.2f}, beat={beat:.1%}) | "
        f"ROI={roi['mean']:+.2%} ± {roi['se']*100:.2f}pp (t={roi['t_stat']:+5.2f}, p={roi['p_value']:.4f})"
    )


def main() -> None:
    report = run_full_clv_study()
    out_path = default_cache_dir() / "v1_1_clv_softbook_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"=== v1.1 CLV & SOFT-BOOK MISPRICING STUDY (N={report['n_matches']} matches, 19/20-25/26) ===")
    print(f"Data Hygiene Purged Upstream Glitches: {report['data_hygiene_audit']}")

    print("\n--- EXP 1: PURE PINNACLE OPENING vs. PINNACLE CLOSING CLV AUDIT ---")
    for k, v in report["exp1_pinnacle_clv"].items():
        print(_fmt_row(k, v, is_ah=("AH" in k)))

    print("\n--- EXP 2: SOFT-BOOK 1X2 MISPRICING + ODDS-BAND DECOMPOSITION ---")
    for k, v in report["exp2_softbook_1x2"].items():
        print(_fmt_row(k, v, is_ah=False))

    print("\n--- EXP 3: CLEAN QUARTER-LINE ASIAN HANDICAP MISPRICING (SANITY-GUARDED) ---")
    for k, v in report["exp3_softbook_ah"].items():
        print(_fmt_row(k, v, is_ah=True))

    print("\n--- EXP 4: CLEAN OVER/UNDER 2.5 MISPRICING (SANITY-GUARDED) ---")
    for k, v in report["exp4_softbook_ou25"].items():
        print(_fmt_row(k, v, is_ah=False))

    print("\n--- EXP 5A: PINNACLE CLOSING SHIN CALIBRATION (EXPLAINING LONGSHOT DRAG) ---")
    for bkt, s in report["exp5_shin_calibration"].items():
        print(
            f"  {bkt:22s}: n={s['n']:5d} | ShinClose={s['mean_shin_close']:.4f} | "
            f"ActualHit={s['actual_hit_rate']:.4f} | Diff={s['diff_pp']:+.2f}pp"
        )

    print("\n--- EXP 5B: RETAIL VIG SHADING ASYMMETRY (Mean EV vs. Pinnacle Shin Opening) ---")
    for bname, buckets in report["exp5_retail_shading_asymmetry"].items():
        print(f"  [{bname}]")
        for bkt, stats in buckets.items():
            print(f"    {bkt:22s}: n={stats['n']:5d} | mean_EV={stats['mean_ev']:.4f} | P(EV>=1.00)={stats['pct_pos_ev']:.1%}")

    print("\n--- EXP 6: CROSS-ERA STABILITY (Era A: 19/20-21/22 vs Era B: 22/23-25/26) ---")
    for era, sub in report["exp6_cross_era_stability"].items():
        print(f"  [{era}, matches={sub['n_matches']}]")
        for k, v in sub.items():
            if k == "n_matches":
                continue
            print(_fmt_row(k, v, is_ah=("AH" in k)))

    print(f"\nSaved full JSON report to: {out_path}")


if __name__ == "__main__":
    main()
