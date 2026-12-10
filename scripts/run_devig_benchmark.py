#!/usr/bin/env python3
"""Run v1.2 5-Method De-Vigging & Favorite-Longshot Calibration Benchmark (0 Odds API credits)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from beidan.features.clv_audit import load_clv_dataset
from beidan.features.devig_benchmark import run_devig_benchmark
from beidan.features.loader import default_cache_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v1.2 5-method de-vigging benchmark.")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Optional cached Football-Data CSV root.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Directory to save machine-readable JSON report.")
    args = parser.parse_args()

    cache_root = args.cache_dir or default_cache_dir()
    out_dir = args.out_dir or (Path(__file__).resolve().parents[1] / "reports")
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_clv_dataset(cache_dir=cache_root)
    report = run_devig_benchmark(df=df)
    out_path = out_dir / "v1_2_devig_benchmark_report.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"=== v1.2 5-METHOD DE-VIGGING BENCHMARK "
        f"(N={report['n_matches']} matches, {report['n_outcomes']} outcomes, 19/20-25/26) ==="
    )
    for method, cal in report["closing_calibration"].items():
        errs = " / ".join(f"{b['error_pp']:+.2f}pp" for b in cal["buckets"].values())
        print(
            f"  {method:14s} | LL={cal['log_loss']:.5f} | Brier={cal['brier_score']:.5f} | "
            f"ECE={cal['ece_10bin_pp']:.3f}pp | Tail->Fav: {errs}"
        )
    print(f"\nSaved full JSON report to: {out_path}")


if __name__ == "__main__":
    main()
