#!/usr/bin/env python3
"""Run v1.4 Peer-Review Statistical Hardening, Glitch Log & Immutable Manifest Audit (0 API credits)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from beidan.features.clv_audit import extract_upstream_glitch_log
from beidan.features.loader import default_cache_dir
from beidan.features.peer_review_hardening import (
    build_data_manifest,
    load_hardening_dataset,
    run_peer_review_hardening_study,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v1.4 peer-review statistical hardening audit.")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Optional cached Football-Data CSV root.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Directory to save JSON reports & data manifest.")
    parser.add_argument(
        "--verify-manifest",
        type=Path,
        default=None,
        help="Optional path to an expected data_manifest.json to verify SHA-256 digests against.",
    )
    args = parser.parse_args()

    cache_root = args.cache_dir or default_cache_dir()
    out_dir = args.out_dir or (Path(__file__).resolve().parents[1] / "reports")
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_hardening_dataset(cache_dir=cache_root)
    report = run_peer_review_hardening_study(
        df=df,
        cache_dir=cache_root,
        expected_manifest_path=args.verify_manifest,
    )
    manifest = build_data_manifest(cache_dir=cache_root)
    glitch_log = extract_upstream_glitch_log(df)

    report_path = out_dir / "v1_4_hardening_report.json"
    manifest_path = out_dir / "data_manifest.json"
    glitch_path = out_dir / "glitch_exclusion_log.json"

    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    glitch_path.write_text(
        json.dumps(
            {
                "n_excluded_quotes": len(glitch_log),
                "sanity_rules": {
                    "max_two_way_ratio_vs_pin_open": 1.15,
                    "max_ah_odds": 3.5,
                    "max_ou25_odds": 4.0,
                },
                "records": glitch_log,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(
        f"=== v1.4 PEER-REVIEW HARDENING AUDIT (N={report['n_matches']} matches, "
        f"{report['n_leagues']} leagues, manifest_sha256={manifest['combined_sha256'][:12]}..., "
        f"verified={report['data_manifest_summary']['verification'].get('verified')}) ==="
    )
    nested = report["nested_chronological_devig"]
    print(
        f"\n--- 1. STRICT NESTED DE-VIG VALIDATION (Frozen Era-A Winner: {nested['frozen_winner']}; "
        f"LOO 4-Model CLV={nested['era_b_blind_loo_4model_clv']:+.2%}, t={nested['era_b_blind_loo_4model_clv_t']:+.2f}) ---"
    )
    for m, row in nested["methods"].items():
        print(
            f"  {m:13s} | EraA(Select) ECE={row['era_a_select_ece_pp']:.3f}pp LL={row['era_a_select_ll']:.5f} | "
            f"EraB(Blind) ECE={row['era_b_holdout_ece_pp']:.3f}pp LL={row['era_b_holdout_ll']:.5f}"
        )

    print("\n--- 2. PRIMARY CONFIRMATORY LEDGER (1-Bet/Match, Clustered SEs, Null-Centered Block Bootstrap, BH-FDR) ---")
    for r in report["primary_hypothesis_ledger"]:
        ci = r["boot_ci_95"]
        print(
            f"  {r['id']:32s} | N={r['n']:4d} | CLV={r['non_circular_clv_mean']:+.2%}(t={r['non_circular_clv_t']:+5.1f}) | "
            f"ROI={r['roi_mean']:+.2%} | SE(iid/day/lgS)={r['se_iid']*100:.2f}/{r['se_matchday']*100:.2f}/{r['se_league_season']*100:.2f}pp | "
            f"95%CI=[{ci[0]:+.1%},{ci[1]:+.1%}] | t_d={r['t_matchday']:+5.2f} p_d={r['p_matchday']:.4f} p_boot={r['p_boot']:.4f} q_FDR={r['q_bh_fdr']:.4f}"
        )

    print("\n--- 3. QUOTE-SLIPPAGE / NON-SYNCHRONICITY HAIRCUT STRESS TEST ---")
    for h in report["slippage_haircut_curve"]:
        x1, x2 = h["max1x2_under2"], h["cleanmax_ah_102"]
        print(
            f"  Haircut -{h['haircut_bps']:3d}bps | 1X2<2(N={x1['n']}): {x1['roi']:+.2%} ± {x1['se_matchday']*100:.2f}pp (t_d={x1['t_matchday']:+5.2f}) | "
            f"AH>=1.02(N={x2['n']}): {x2['roi']:+.2%} ± {x2['se_matchday']*100:.2f}pp (t_d={x2['t_matchday']:+5.2f})"
        )

    print(f"\nSaved hardening report to: {report_path}")
    print(f"Saved immutable manifest to: {manifest_path}")
    print(f"Saved row-level glitch log ({len(glitch_log)} quotes) to: {glitch_path}")


if __name__ == "__main__":
    main()
