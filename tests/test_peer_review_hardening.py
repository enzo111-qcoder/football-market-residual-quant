"""Unit tests for v1.4 cluster-robust inference, multiplicity adjustment, and 1-bet/match hygiene."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from beidan.features.clv_audit import eval_1x2_rule, eval_ah_rule, extract_upstream_glitch_log
from beidan.features.devig_benchmark import _eval_line_shopping
from beidan.features.peer_review_hardening import verify_data_manifest
from beidan.features.stats_inference import (
    benjamini_hochberg_adjust,
    bonferroni_adjust,
    clustered_mean_summary,
)


def test_clustered_se_reduces_to_iid_when_one_obs_per_cluster() -> None:
    vals = [1.0, -1.0, 0.8, -1.0, 0.9, 1.2]
    clusters = [f"c{i}" for i in range(len(vals))]
    s = clustered_mean_summary(vals, clusters, n_boot=500, seed=7)
    assert s.n == 6
    assert s.n_clusters == 6
    assert s.se_cluster == pytest.approx(s.se_iid, abs=1e-12)


def test_clustered_se_inflates_under_positive_within_cluster_correlation() -> None:
    # Two clusters where every observation within a cluster shares the exact same outcome
    vals = [1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0]
    clusters = ["day1", "day1", "day1", "day1", "day2", "day2", "day2", "day2"]
    s = clustered_mean_summary(vals, clusters, n_boot=500, seed=42)
    assert s.n_clusters == 2
    assert s.se_cluster > s.se_iid * 2.0


def test_block_bootstrap_ci_is_deterministic_with_seed() -> None:
    vals = [0.2, 0.3, 0.1, 0.4, -0.1, 0.25, 0.35, 0.15]
    clusters = ["d1", "d1", "d2", "d2", "d3", "d3", "d4", "d4"]
    s1 = clustered_mean_summary(vals, clusters, n_boot=1000, seed=123)
    s2 = clustered_mean_summary(vals, clusters, n_boot=1000, seed=123)
    assert s1.ci_lo_boot == pytest.approx(s2.ci_lo_boot)
    assert s1.ci_hi_boot == pytest.approx(s2.ci_hi_boot)
    assert s1.ci_lo_boot <= s1.mean <= s1.ci_hi_boot


def test_bh_fdr_and_bonferroni_exact_values() -> None:
    p = [0.001, 0.01, 0.04, 0.50]
    q = benjamini_hochberg_adjust(p)
    b = bonferroni_adjust(p)
    # Sorted ranks: 0.001*4/1=0.004, 0.01*4/2=0.02, 0.04*4/3=0.05333, 0.50*4/4=0.50
    assert q == pytest.approx([0.004, 0.02, 0.04 * 4.0 / 3.0, 0.50], abs=1e-9)
    assert b == pytest.approx([0.004, 0.04, 0.16, 1.0], abs=1e-9)


def test_one_bet_per_match_prevents_multi_side_double_counting() -> None:
    # Single match where BOTH home and away exceed EV >= 1.00
    df = pd.DataFrame(
        [
            {
                "y_1x2": 0,
                "fav_is_h": 1,
                "hg": 2,
                "ag": 0,
                "po_h": 0.50,
                "po_d": 0.25,
                "po_a": 0.25,
                "pc_h": 0.50,
                "pc_d": 0.25,
                "pc_a": 0.25,
                "MaxH": 2.10,  # EV = 1.05 (highest!)
                "MaxD": 4.05,  # EV = 1.0125
                "MaxA": 4.10,  # EV = 1.025
                "AHh": -0.5,
                "AHCh": -0.5,
                "PAHH": 1.95,
                "PAHA": 1.95,
                "po_ahh": 0.50,
                "po_aha": 0.50,
                "pc_ahh": 0.50,
                "pc_aha": 0.50,
                "MaxAHH": 2.10,  # EV = 1.05 (highest!)
                "MaxAHA": 2.04,  # EV = 1.02
            }
        ]
    )
    r1_single = eval_1x2_rule(df, ("MaxH", "MaxD", "MaxA"), 1.00, one_bet_per_match=True)
    r1_multi = eval_1x2_rule(df, ("MaxH", "MaxD", "MaxA"), 1.00, one_bet_per_match=False)
    assert r1_single["n"] == 1
    assert r1_multi["n"] == 3
    assert r1_single["avg_odds"] == pytest.approx(2.10)

    ah_single = eval_ah_rule(df, ("MaxAHH", "MaxAHA"), 1.01, one_bet_per_match=True)
    ah_multi = eval_ah_rule(df, ("MaxAHH", "MaxAHA"), 1.01, one_bet_per_match=False)
    assert ah_single["n"] == 1
    assert ah_multi["n"] == 2
    assert ah_single["avg_odds"] == pytest.approx(2.10)


def test_devig_line_shopping_enforces_one_bet_and_noncircular_clv() -> None:
    p_open = np.array([[0.50, 0.25, 0.25]], dtype=float)
    p_close_nc = np.array([[0.52, 0.24, 0.24]], dtype=float)
    p_close_same = np.array([[0.55, 0.22, 0.23]], dtype=float)
    max_odds = np.array([[2.10, 4.05, 4.08]], dtype=float)
    y = np.array([0], dtype=int)

    res = _eval_line_shopping(
        p_open, p_close_nc, p_close_same, max_odds, y, 1.00, (1.01, 999.0), one_bet_per_match=True
    )
    assert res["n"] == 1
    assert res["avg_odds"] == pytest.approx(2.10)
    # Non-circular CLV uses p_close_nc (2.10 * 0.52 - 1 = +0.092), distinct from same-method (+0.155)
    assert res["clv"]["mean"] == pytest.approx(2.10 * 0.52 - 1.0, abs=1e-4)
    assert res["clv_same_method"]["mean"] == pytest.approx(2.10 * 0.55 - 1.0, abs=1e-4)


def test_chart_generator_is_json_driven_and_reproducible(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "scripts" / "generate_charts.py"
    spec = importlib.util.spec_from_file_location("generate_charts_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Empty reports directory must raise FileNotFoundError (proves zero hardcoded fallback arrays)
    empty_reports = tmp_path / "empty_reports"
    empty_reports.mkdir()
    with pytest.raises(FileNotFoundError):
        mod.make_hardening_audit_v14(reports_dir=empty_reports, out_dir=tmp_path)

    # Committed machine-readable reports/ must regenerate all 6 PNGs cleanly
    reports_dir = repo_root / "reports"
    out_dir = tmp_path / "charts"
    paths = mod.generate_all(reports_dir=reports_dir, out_dir=out_dir)
    assert len(paths) == 6
    for p in paths:
        assert p.exists() and p.stat().st_size > 10_000


def test_null_recentered_bootstrap_pvalue_validity() -> None:
    # Exact zero-mean clustered sample: null-recentered p_boot must be ~1.0 (not falsely tiny)
    zero_vals = [1.0, -1.0, 0.5, -0.5, 2.0, -2.0, 0.8, -0.8]
    zero_cl = ["d1", "d2", "d3", "d4", "d5", "d6", "d7", "d8"]
    s0 = clustered_mean_summary(zero_vals, zero_cl, n_boot=1000, seed=7)
    assert s0.mean == pytest.approx(0.0)
    assert s0.p_boot > 0.9

    # Strong positive signal: null-recentered p_boot < 0.05 and strictly >= 1/(B+1)
    pos_vals = [0.8, 0.9, 1.1, 0.7, 1.0, 0.85, 0.95, 1.05, 0.75, 0.9]
    pos_cl = [f"c{i}" for i in range(len(pos_vals))]
    s1 = clustered_mean_summary(pos_vals, pos_cl, n_boot=1000, seed=7)
    assert (1.0 / 1001.0) <= s1.p_boot < 0.01


def test_verify_data_manifest_passes_and_detects_tampering() -> None:
    manifest = {
        "n_files": 2,
        "total_bytes": 200,
        "combined_sha256": "abc123",
        "files": {
            "1920/E0.csv": {"sha256": "h1", "bytes": 100, "tier": "Tier1_Top5"},
            "1920/D1.csv": {"sha256": "h2", "bytes": 100, "tier": "Tier1_Top5"},
        },
    }
    ok = verify_data_manifest(manifest, manifest)
    assert ok["verified"] is True
    assert ok["n_files_verified"] == 2

    tampered = {
        **manifest,
        "files": {
            "1920/E0.csv": {"sha256": "TAMPERED", "bytes": 100, "tier": "Tier1_Top5"},
            "1920/D1.csv": {"sha256": "h2", "bytes": 100, "tier": "Tier1_Top5"},
        },
    }
    with pytest.raises(ValueError, match="verification failed"):
        verify_data_manifest(tampered, manifest)


def test_extract_upstream_glitch_log_returns_row_level_records() -> None:
    df = pd.DataFrame(
        [
            {
                "season": "2526",
                "league": "E0",
                "date": pd.Timestamp("2025-11-29"),
                "HomeTeam": "Arsenal",
                "AwayTeam": "Chelsea",
                "PAHH": 1.90,
                "PAHA": 2.00,
                "MaxAHH": 1.92,
                "MaxAHA": 22.00,
            },
            {
                "season": "2526",
                "league": "E0",
                "date": pd.Timestamp("2025-11-30"),
                "HomeTeam": "Liverpool",
                "AwayTeam": "Everton",
                "PAHH": 1.95,
                "PAHA": 1.95,
                "MaxAHH": 1.98,
                "MaxAHA": 2.02,
            },
        ]
    )
    recs = extract_upstream_glitch_log(df)
    assert len(recs) == 1
    assert recs[0]["league"] == "E0"
    assert recs[0]["date"] == "2025-11-29"
    assert recs[0]["home_team"] == "Arsenal"
    assert recs[0]["field"] == "MaxAHA"
    assert recs[0]["raw_odds"] == pytest.approx(22.0)
    assert "odds>3.50" in str(recs[0]["reason"])
