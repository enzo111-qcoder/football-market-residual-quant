#!/usr/bin/env python3
"""Run v1.1 Opening-to-Closing CLV Audit & Soft-Book Mispricing Study (0 Odds API credits)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from beidan.features.clv_audit import load_clv_dataset, run_full_clv_study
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
    parser = argparse.ArgumentParser(description="Run v1.1 opening-to-closing CLV & soft-book study.")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Optional cached Football-Data CSV root.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Directory to save machine-readable JSON report.")
    args = parser.parse_args()

    cache_root = args.cache_dir or default_cache_dir()
    out_dir = args.out_dir or (Path(__file__).resolve().parents[1] / "reports")
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_clv_dataset(cache_dir=cache_root)
    report = run_full_clv_study(df=df)
    out_path = out_dir / "v1_1_clv_softbook_report.json"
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
    print(f"\nSaved full JSON report to: {out_path}")


if __name__ == "__main__":
    main()
