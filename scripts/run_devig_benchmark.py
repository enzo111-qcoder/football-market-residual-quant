#!/usr/bin/env python3
"""Run v1.2 5-Method De-Vigging & Favorite-Longshot Calibration Benchmark (0 Odds API credits)."""

from __future__ import annotations

import json

from beidan.features.devig_benchmark import run_devig_benchmark
from beidan.features.loader import default_cache_dir


def main() -> None:
    report = run_devig_benchmark()
    out_path = default_cache_dir() / "v1_2_devig_benchmark_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"=== v1.2 5-METHOD DE-VIGGING BENCHMARK "
        f"(N={report['n_matches']} matches, {report['n_outcomes']} outcomes, 19/20-25/26) ==="
    )

    print("\n--- 1. PINNACLE CLOSING CALIBRATION (LogLoss, Brier, 10-Bin ECE & Tail->Fav Error) ---")
    for method, cal in report["closing_calibration"].items():
        errs = " / ".join(f"{b['error_pp']:+.2f}pp" for b in cal["buckets"].values())
        print(
            f"  {method:14s} | LL={cal['log_loss']:.5f} | Brier={cal['brier_score']:.5f} | "
            f"ECE={cal['ece_10bin_pp']:.3f}pp | Tail->Fav: {errs}"
        )

    print("\n--- 2. DOWNSTREAM SOFT-BOOK 1X2 LINE-SHOPPING (MarketMax vs. Opening Fair Odds) ---")
    for method, slices in report["downstream_line_shopping"].items():
        print(f"  [{method}]")
        for sname, r in slices.items():
            clv, roi = r["clv"], r["roi"]
            print(
                f"    {sname:20s} | N={r['n']:5d} | AvgO={r['avg_odds']:.2f} | "
                f"CLV={clv['mean']:+.2%} (t={clv['t_stat']:+5.2f}) | "
                f"ROI={roi['mean']:+.2%} ± {roi['se']*100:.2f}pp (t={roi['t_stat']:+5.2f}, p={roi['p_value']:.4f})"
            )

    print("\n--- 3. CROSS-ERA STABILITY (Era A: 19/20-21/22 vs Era B: 22/23-25/26) ---")
    for method, eras in report["cross_era_stability"].items():
        print(f"  [{method}]")
        for ename, sub in eras.items():
            r = sub["max_1x2_under_2_0"]
            clv, roi = r["clv"], r["roi"]
            print(
                f"    {ename:16s} | CloseECE={sub['close_ece_pp']:.3f}pp | "
                f"Max<2.0: N={r['n']:4d}, CLV={clv['mean']:+.2%} (t={clv['t_stat']:+5.2f}), "
                f"ROI={roi['mean']:+.2%} ± {roi['se']*100:.2f}pp (t={roi['t_stat']:+5.2f})"
            )

    print(f"\nSaved full JSON report to: {out_path}")


if __name__ == "__main__":
    main()
