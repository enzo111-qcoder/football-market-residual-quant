#!/usr/bin/env python3
"""Run Phase 1 Top-5 European League Feature Engineering & Walk-Forward Backtest."""

from __future__ import annotations

import json
from pathlib import Path

from beidan.features.engineering import build_features
from beidan.features.loader import load_historical_matches
from beidan.features.residual_model import run_walkforward_backtest


def main() -> None:
    print("Step 1: Downloading/loading 5 seasons x 5 Top European leagues (0 Odds API credits)...")
    raw = load_historical_matches()
    print(f"Loaded {len(raw)} matches with valid Pinnacle odds.")
    print("Seasons:", raw.groupby("season").size().to_dict())
    print("Leagues:", raw.groupby("league").size().to_dict())

    print("\nStep 2: Engineering 3 feature groups (strictly chronological, zero leakage)...")
    feat_df = build_features(raw)
    post_intl_cnt = int(feat_df["is_post_intl_break"].sum())
    print(f"Feature frame shape: {feat_df.shape}, detected post-intl-break matches: {post_intl_cnt}")

    print("\nStep 3: Running strict walk-forward backtest (Train 21-24 | Val 24-25 | Blind Test 25-26)...")
    report = run_walkforward_backtest(feat_df)

    out_path = Path(__file__).resolve().parents[1] / "data" / "football_data" / "phase1_backtest_report.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full JSON report to: {out_path}\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
