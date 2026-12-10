#!/usr/bin/env python3
"""Run v1.3 15-League European Market Efficiency Frontier Study (0 Odds API credits)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from beidan.features.efficiency_frontier import load_15league_dataset, run_efficiency_frontier_study
from beidan.features.loader import default_cache_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v1.3 15-league efficiency frontier study.")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Optional cached Football-Data CSV root.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Directory to save machine-readable JSON report.")
    args = parser.parse_args()

    cache_root = args.cache_dir or default_cache_dir()
    out_dir = args.out_dir or (Path(__file__).resolve().parents[1] / "reports")
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_15league_dataset(cache_dir=cache_root)
    report = run_efficiency_frontier_study(df=df)
    out_path = out_dir / "v1_3_efficiency_frontier_report.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"=== v1.3 15-LEAGUE EUROPEAN MARKET EFFICIENCY FRONTIER "
        f"(N={report['n_matches']} matches, {report['n_outcomes']} outcomes, 19/20-25/26) ==="
    )
    for tname, sub in report["h3_tier_summary"].items():
        r1 = sub["power_max1x2_under2"]
        ah = sub["cleanmax_ah_102"]
        print(
            f"  {tname:15s} | N={sub['n_matches']:5d} | PinVig={sub['pin_close_vig_pct']:.2f}% | "
            f"1X2<2 ROI={r1['roi']['mean']:+.2%} (n={r1['n']}) | AH1.02 ROI={ah['roi']['mean']:+.2%} (n={ah['n']})"
        )
    print(f"\nSaved full JSON report to: {out_path}")


if __name__ == "__main__":
    main()
