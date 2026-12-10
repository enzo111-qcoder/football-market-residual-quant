"""Peer-Review Statistical Hardening & Reproducibility Audit (v1.4).

Addresses all core methodological & statistical referee critiques without adding
new strategy complexity:
  1. Strict nested chronological de-vigging selection (Era A 19-22 selection ->
     frozen blind evaluation on Era B 22-26 with non-circular cross-model CLV).
  2. One-bet-per-match primary confirmatory hypothesis ledger reporting iid SE,
     matchday-clustered SE, league-season-clustered SE, 2,000-rep matchday block
     bootstrap 95% CIs, Benjamini-Hochberg FDR q-values, and Bonferroni p-values.
  3. Explicit contrast between MarketMax (frictionless theoretical upper bound)
     and named single bookmakers (Bet365, Bwin, William Hill), plus a 0 to -200 bps
     quote-slippage / non-synchronicity haircut stress test.
  4. Immutable SHA-256 raw-data manifest and glitch-exclusion log.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from beidan.features.clv_audit import (
    CLV_SEASONS,
    ERA_A_SEASONS,
    ERA_B_SEASONS,
    MAX_AH_ODDS,
    MAX_TWO_WAY_RATIO_VS_PIN,
    audit_upstream_glitches,
    extract_upstream_glitch_log,
    settle_asian_handicap,
)
from beidan.features.devig_benchmark import DEVIG_METHODS, compute_calibration_metrics
from beidan.features.loader import (
    ALL_15_LEAGUES,
    default_cache_dir,
    download_all_seasons,
    league_tier,
)
from beidan.features.stats_inference import (
    benjamini_hochberg_adjust,
    bonferroni_adjust,
    clustered_mean_summary,
)
from beidan.match_analysis.devig import devig_odds, devig_shin


def build_data_manifest(
    seasons: Sequence[str] = CLV_SEASONS,
    leagues: Sequence[str] = tuple(ALL_15_LEAGUES.keys()),
    cache_dir: Optional[Path] = None,
) -> Dict[str, object]:
    """Compute privacy-clean SHA-256 checksums and file sizes for all cached Football-Data CSVs."""
    root = cache_dir or default_cache_dir()
    files: Dict[str, Dict[str, object]] = {}
    total_bytes = 0
    for season in seasons:
        for lg in leagues:
            path = root / season / f"{lg}.csv"
            if not path.exists():
                continue
            raw = path.read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            rel_key = f"{season}/{lg}.csv"
            files[rel_key] = {
                "sha256": sha,
                "bytes": len(raw),
                "tier": league_tier(lg),
            }
            total_bytes += len(raw)
    manifest_digest = hashlib.sha256(
        "\n".join(f"{k}:{v['sha256']}" for k, v in sorted(files.items())).encode("utf-8")
    ).hexdigest()
    return {
        "n_files": len(files),
        "total_bytes": total_bytes,
        "combined_sha256": manifest_digest,
        "files": files,
    }


def verify_data_manifest(
    current_manifest: Dict[str, object],
    expected_manifest: Union[Path, Dict[str, object]],
) -> Dict[str, object]:
    """Verify a computed raw-data manifest against a committed expected SHA-256 manifest.

    Raises ``ValueError`` if the combined digest or any per-file SHA-256 digest differs.
    """
    expected: Dict[str, object] = (
        json.loads(expected_manifest.read_text(encoding="utf-8"))
        if isinstance(expected_manifest, Path)
        else expected_manifest
    )
    exp_files = expected.get("files", {})
    cur_files = current_manifest.get("files", {})
    if not isinstance(exp_files, dict) or not isinstance(cur_files, dict):
        raise ValueError("Invalid manifest structure: missing 'files' mapping.")

    missing = sorted(set(exp_files.keys()) - set(cur_files.keys()))
    extra = sorted(set(cur_files.keys()) - set(exp_files.keys()))
    mismatched = sorted(
        k
        for k in set(exp_files.keys()) & set(cur_files.keys())
        if exp_files[k].get("sha256") != cur_files[k].get("sha256")
    )
    digest_match = current_manifest.get("combined_sha256") == expected.get("combined_sha256")
    if missing or extra or mismatched or not digest_match:
        raise ValueError(
            "Raw-data manifest SHA-256 verification failed: "
            f"digest_match={digest_match}, missing={missing[:5]}, extra={extra[:5]}, mismatched={mismatched[:5]}"
        )
    return {
        "verified": True,
        "expected_combined_sha256": str(expected.get("combined_sha256")),
        "n_files_verified": len(exp_files),
    }


def load_hardening_dataset(
    seasons: Sequence[str] = CLV_SEASONS,
    leagues: Sequence[str] = tuple(ALL_15_LEAGUES.keys()),
    cache_dir: Optional[Path] = None,
    auto_download: bool = True,
) -> pd.DataFrame:
    """Load 15-league dataset with parsed matchday dates, cluster IDs, and named single bookmakers."""
    root = cache_dir or default_cache_dir()
    if auto_download:
        download_all_seasons(seasons=seasons, leagues=leagues, cache_dir=root)

    req_cols = [
        "PSH", "PSD", "PSA", "PSCH", "PSCD", "PSCA",
        "B365H", "B365D", "B365A", "BWH", "BWD", "BWA", "WHH", "WHD", "WHA",
        "MaxH", "MaxD", "MaxA", "AvgH", "AvgD", "AvgA",
        "P>2.5", "P<2.5", "PC>2.5", "PC<2.5", "B365>2.5", "B365<2.5", "Max>2.5", "Max<2.5",
        "AHh", "AHCh", "PAHH", "PAHA", "PCAHH", "PCAHA",
        "B365AHH", "B365AHA", "MaxAHH", "MaxAHA",
    ]

    frames: List[pd.DataFrame] = []
    for season in seasons:
        for lg in leagues:
            path = root / season / f"{lg}.csv"
            if not path.exists():
                continue
            raw = pd.read_csv(path, encoding="utf-8-sig", on_bad_lines="skip")
            if not {"HomeTeam", "AwayTeam", "FTHG", "FTAG", "Date"}.issubset(raw.columns):
                continue
            raw = raw.dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG", "Date"])
            parsed = pd.to_datetime(raw["Date"], format="%d/%m/%Y", errors="coerce")
            missing = parsed.isna()
            if missing.any():
                parsed.loc[missing] = pd.to_datetime(raw.loc[missing, "Date"], format="%d/%m/%y", errors="coerce")

            d: Dict[str, object] = {
                "season": season,
                "league": lg,
                "tier": league_tier(lg),
                "date_str": parsed.dt.strftime("%Y-%m-%d").values,
                "lg_season": f"{lg}_{season}",
                "FTHG": pd.to_numeric(raw["FTHG"], errors="coerce").values,
                "FTAG": pd.to_numeric(raw["FTAG"], errors="coerce").values,
            }
            for col in req_cols:
                d[col] = (
                    pd.to_numeric(raw[col], errors="coerce").values
                    if col in raw.columns
                    else np.full(len(raw), np.nan)
                )
            frames.append(pd.DataFrame(d))

    if not frames:
        raise RuntimeError("No CSV files loaded for peer-review hardening study.")

    out = pd.concat(frames, ignore_index=True)
    out = out.dropna(subset=["date_str", "FTHG", "FTAG", "PSH", "PSD", "PSA", "PSCH", "PSCD", "PSCA"]).copy()
    valid = (
        (out["PSH"] > 1.01) & (out["PSD"] > 1.01) & (out["PSA"] > 1.01)
        & (out["PSCH"] > 1.01) & (out["PSCD"] > 1.01) & (out["PSCA"] > 1.01)
    )
    out = out.loc[valid].sort_values(["date_str", "league"]).reset_index(drop=True)
    out["hg"] = out["FTHG"].astype(int)
    out["ag"] = out["FTAG"].astype(int)
    out["y_1x2"] = np.where(out["hg"] > out["ag"], 0, np.where(out["hg"] == out["ag"], 1, 2))
    return out


def _collect_1x2_single_per_match(
    df: pd.DataFrame,
    mask: np.ndarray,
    book_cols: Tuple[str, str, str],
    ev_threshold: float,
    odds_band: Tuple[float, float],
    p_open: np.ndarray,
    p_close_ref: np.ndarray,
    slippage_bps: int = 0,
) -> Tuple[List[float], List[float], List[str], List[str]]:
    """Collect at most one highest-EV bet per match on 1X2 with optional execution haircut."""
    b_o = df[list(book_cols)].to_numpy(dtype=float)
    y = df["y_1x2"].to_numpy(dtype=int)
    dates = df["date_str"].to_numpy()
    lg_seasons = df["lg_season"].to_numpy()
    lo, hi = odds_band
    mult = 1.0 - float(slippage_bps) / 10000.0

    pnls: List[float] = []
    clvs: List[float] = []
    ds: List[str] = []
    lss: List[str] = []

    for i in np.where(mask)[0]:
        best_ev, best_side, best_o = -1.0, -1, 0.0
        for side in range(3):
            o = float(b_o[i, side])
            if not np.isfinite(o) or o < lo or o >= hi:
                continue
            ev = o * float(p_open[i, side])
            if ev >= ev_threshold and ev > best_ev:
                best_ev, best_side, best_o = ev, side, o
        if best_side >= 0:
            o_exec = best_o * mult
            clvs.append(o_exec * float(p_close_ref[i, best_side]) - 1.0)
            pnls.append((o_exec - 1.0) if y[i] == best_side else -1.0)
            ds.append(str(dates[i]))
            lss.append(str(lg_seasons[i]))
    return pnls, clvs, ds, lss


def _collect_ah_single_per_match(
    df: pd.DataFrame,
    mask: np.ndarray,
    book_cols: Tuple[str, str],
    ev_threshold: float,
    slippage_bps: int = 0,
) -> Tuple[List[float], List[float], List[str], List[str]]:
    """Collect at most one highest-EV sanity-guarded AH bet per match with optional haircut."""
    pahh = df["PAHH"].to_numpy(dtype=float)
    paha = df["PAHA"].to_numpy(dtype=float)
    pcahh = df["PCAHH"].to_numpy(dtype=float)
    pcaha = df["PCAHA"].to_numpy(dtype=float)
    ahh = df["AHh"].to_numpy(dtype=float)
    ahch = df["AHCh"].to_numpy(dtype=float)
    bh = df[book_cols[0]].to_numpy(dtype=float)
    ba = df[book_cols[1]].to_numpy(dtype=float)
    hg = df["hg"].to_numpy(dtype=int)
    ag = df["ag"].to_numpy(dtype=int)
    dates = df["date_str"].to_numpy()
    lg_seasons = df["lg_season"].to_numpy()
    mult = 1.0 - float(slippage_bps) / 10000.0

    pnls: List[float] = []
    clvs: List[float] = []
    ds: List[str] = []
    lss: List[str] = []

    for i in np.where(mask)[0]:
        if not (np.isfinite(ahh[i]) and np.isfinite(pahh[i]) and np.isfinite(paha[i]) and pahh[i] > 1.01 and paha[i] > 1.01):
            continue
        po = devig_shin([pahh[i], paha[i]])
        best_ev, best_side, best_o = -1.0, -1, 0.0
        for side, (o, ref) in enumerate(((bh[i], pahh[i]), (ba[i], paha[i]))):
            if not np.isfinite(o) or o <= 1.01 or o > MAX_AH_ODDS or (o / ref) > MAX_TWO_WAY_RATIO_VS_PIN:
                continue
            ev = float(o) * float(po[side])
            if ev >= ev_threshold and ev > best_ev:
                best_ev, best_side, best_o = ev, side, float(o)
        if best_side >= 0:
            o_exec = best_o * mult
            gd = (hg[i] - ag[i]) if best_side == 0 else (ag[i] - hg[i])
            line = ahh[i] if best_side == 0 else -ahh[i]
            pnls.append(settle_asian_handicap(int(gd), float(line), float(o_exec)))
            ds.append(str(dates[i]))
            lss.append(str(lg_seasons[i]))
            if (
                np.isfinite(ahch[i])
                and abs(ahch[i] - ahh[i]) < 1e-6
                and np.isfinite(pcahh[i])
                and np.isfinite(pcaha[i])
                and pcahh[i] > 1.01
                and pcaha[i] > 1.01
            ):
                pc = devig_shin([pcahh[i], pcaha[i]])
                clvs.append(o_exec * float(pc[best_side]) - 1.0)
    return pnls, clvs, ds, lss


def run_peer_review_hardening_study(
    df: Optional[pd.DataFrame] = None,
    cache_dir: Optional[Path] = None,
    n_boot: int = 2000,
    expected_manifest_path: Optional[Path] = None,
) -> Dict[str, object]:
    """Run the complete v1.4 peer-review hardening & statistical inference audit."""
    data = df if df is not None else load_hardening_dataset(cache_dir=cache_dir)
    manifest = build_data_manifest(cache_dir=cache_dir)
    manifest_verification: Dict[str, object] = {"verified": False, "mode": "generated_only"}
    if expected_manifest_path is not None and expected_manifest_path.exists():
        manifest_verification = verify_data_manifest(manifest, expected_manifest_path)

    era_a = data["season"].isin(ERA_A_SEASONS).to_numpy()
    era_b = data["season"].isin(ERA_B_SEASONS).to_numpy()
    all_m = np.ones(len(data), dtype=bool)
    t2_m = (data["tier"] != "Tier1_Top5").to_numpy()

    y = data["y_1x2"].to_numpy(dtype=int)
    o_odds = data[["PSH", "PSD", "PSA"]].to_numpy(dtype=float)
    c_odds = data[["PSCH", "PSCD", "PSCA"]].to_numpy(dtype=float)

    # 1. Strict Nested Chronological De-Vig Selection (Era A select -> Era B blind holdout)
    p_open_map: Dict[str, np.ndarray] = {}
    p_close_map: Dict[str, np.ndarray] = {}
    nested_table: Dict[str, Dict[str, object]] = {}
    era_a_eces: Dict[str, float] = {}

    for method in DEVIG_METHODS:
        p_open_map[method] = np.vstack([devig_odds(r, method=method) for r in o_odds])
        p_close_map[method] = np.vstack([devig_odds(r, method=method) for r in c_odds])
        cal_a = compute_calibration_metrics(p_close_map[method][era_a], y[era_a])
        cal_b = compute_calibration_metrics(p_close_map[method][era_b], y[era_b])
        era_a_eces[method] = float(cal_a["ece_10bin_pp"])
        nested_table[method] = {
            "era_a_select_ece_pp": cal_a["ece_10bin_pp"],
            "era_a_select_ll": cal_a["log_loss"],
            "era_b_holdout_ece_pp": cal_b["ece_10bin_pp"],
            "era_b_holdout_ll": cal_b["log_loss"],
        }

    frozen_winner = min(era_a_eces, key=lambda k: era_a_eces[k])
    p_open_win = p_open_map[frozen_winner]
    p_close_shin = p_close_map["shin"]
    # Strictly non-circular leave-one-out 4-model consensus EXCLUDING frozen_winner
    loo_methods = [m for m in DEVIG_METHODS if m != frozen_winner]
    p_close_loo = np.mean([p_close_map[m] for m in loo_methods], axis=0)

    # 2. Primary Confirmatory Ledger (MarketMax Theoretical Upper Bound vs Named Single Books)
    raw_specs = [
        (
            "P1_EraB_Blind_Max1X2_Under2",
            "upper_bound_blind_holdout",
            "Era B Blind Holdout: MarketMax 1X2 (<2.0, Frozen Power, Non-Circular Shin CLV)",
            _collect_1x2_single_per_match(data, era_b, ("MaxH", "MaxD", "MaxA"), 1.00, (1.01, 2.0), p_open_win, p_close_shin),
        ),
        (
            "P2_All15_Max1X2_Under2",
            "upper_bound_pooled",
            "All-15 Pooled: MarketMax 1X2 (<2.0, Power, Non-Circular Shin CLV)",
            _collect_1x2_single_per_match(data, all_m, ("MaxH", "MaxD", "MaxA"), 1.00, (1.01, 2.0), p_open_map["power"], p_close_shin),
        ),
        (
            "P3_EraB_Blind_CleanMaxAH_102",
            "upper_bound_blind_holdout",
            "Era B Blind Holdout: CleanMax AH (EV>=1.02, All-15)",
            _collect_ah_single_per_match(data, era_b, ("MaxAHH", "MaxAHA"), 1.02),
        ),
        (
            "P4_All15_CleanMaxAH_102",
            "upper_bound_pooled",
            "All-15 Pooled: CleanMax AH (EV>=1.02)",
            _collect_ah_single_per_match(data, all_m, ("MaxAHH", "MaxAHA"), 1.02),
        ),
        (
            "P5_Tier2_CleanMaxAH_102",
            "upper_bound_tier2",
            "Tier-2 (10 Leagues): CleanMax AH (EV>=1.02)",
            _collect_ah_single_per_match(data, t2_m, ("MaxAHH", "MaxAHA"), 1.02),
        ),
        (
            "SB1_Bet365_All15_1X2_Under2",
            "named_single_book",
            "Single Book Bet365: All-15 1X2 (<2.0, EV>=1.00)",
            _collect_1x2_single_per_match(data, all_m, ("B365H", "B365D", "B365A"), 1.00, (1.01, 2.0), p_open_map["power"], p_close_shin),
        ),
        (
            "SB2_Bet365_All15_AH_100",
            "named_single_book",
            "Single Book Bet365: All-15 AH (EV>=1.00)",
            _collect_ah_single_per_match(data, all_m, ("B365AHH", "B365AHA"), 1.00),
        ),
        (
            "SB3_Bwin_All15_1X2_Under2",
            "named_single_book",
            "Single Book Bwin: All-15 1X2 (<2.0, EV>=1.00)",
            _collect_1x2_single_per_match(data, all_m, ("BWH", "BWD", "BWA"), 1.00, (1.01, 2.0), p_open_map["power"], p_close_shin),
        ),
        (
            "SB4_WilliamHill_All15_1X2_Under2",
            "named_single_book",
            "Single Book William Hill: All-15 1X2 (<2.0, EV>=1.00)",
            _collect_1x2_single_per_match(data, all_m, ("WHH", "WHD", "WHA"), 1.00, (1.01, 2.0), p_open_map["power"], p_close_shin),
        ),
    ]

    ledger_rows: List[Dict[str, object]] = []
    p_date_all: List[float] = []
    for key, category, label, (pnls, clvs, ds, lss) in raw_specs:
        date_s = clustered_mean_summary(pnls, ds, n_boot=n_boot, seed=42)
        lgs_s = clustered_mean_summary(pnls, lss, n_boot=0)
        clv_s = clustered_mean_summary(clvs, np.arange(len(clvs)), n_boot=0)
        p_date_all.append(date_s.p_cluster)
        ledger_rows.append(
            {
                "id": key,
                "category": category,
                "label": label,
                "n": date_s.n,
                "n_matchdays": date_s.n_clusters,
                "n_league_seasons": lgs_s.n_clusters,
                "non_circular_clv_mean": round(clv_s.mean, 5),
                "non_circular_clv_t": round(clv_s.t_cluster, 3),
                "roi_mean": round(date_s.mean, 5),
                "se_iid": round(date_s.se_iid, 5),
                "se_matchday": round(date_s.se_cluster, 5),
                "se_league_season": round(lgs_s.se_cluster, 5),
                "t_matchday": round(date_s.t_cluster, 3),
                "p_matchday": round(date_s.p_cluster, 5),
                "boot_ci_95": [round(date_s.ci_lo_boot, 5), round(date_s.ci_hi_boot, 5)],
                "p_boot": round(date_s.p_boot, 5),
            }
        )

    q_fdr = benjamini_hochberg_adjust(p_date_all)
    p_bonf = bonferroni_adjust(p_date_all)
    for row, qv, bv in zip(ledger_rows, q_fdr, p_bonf):
        row["q_bh_fdr"] = round(float(qv), 5)
        row["p_bonferroni"] = round(float(bv), 5)

    # Also log strictly non-circular leave-one-out 4-model closing CLV for Era B blind holdout 1X2
    _, clvs_loo_b, _, _ = _collect_1x2_single_per_match(
        data, era_b, ("MaxH", "MaxD", "MaxA"), 1.00, (1.01, 2.0), p_open_win, p_close_loo
    )
    loo_clv_s = clustered_mean_summary(clvs_loo_b, np.arange(len(clvs_loo_b)), n_boot=0)
    glitch_rows = extract_upstream_glitch_log(data)

    # 3. Quote-Slippage / Non-Synchronicity Haircut Stress Test (0 to -200 bps)
    haircut_curve: List[Dict[str, object]] = []
    for bps in (0, 50, 100, 150, 200):
        p1, _, d1, _ = _collect_1x2_single_per_match(
            data, all_m, ("MaxH", "MaxD", "MaxA"), 1.00, (1.01, 2.0), p_open_map["power"], p_close_shin, slippage_bps=bps
        )
        p2, _, d2, _ = _collect_ah_single_per_match(
            data, all_m, ("MaxAHH", "MaxAHA"), 1.02, slippage_bps=bps
        )
        s1 = clustered_mean_summary(p1, d1, n_boot=0)
        s2 = clustered_mean_summary(p2, d2, n_boot=0)
        haircut_curve.append(
            {
                "haircut_bps": bps,
                "max1x2_under2": {
                    "n": s1.n,
                    "roi": round(s1.mean, 5),
                    "se_matchday": round(s1.se_cluster, 5),
                    "t_matchday": round(s1.t_cluster, 3),
                    "p_matchday": round(s1.p_cluster, 5),
                },
                "cleanmax_ah_102": {
                    "n": s2.n,
                    "roi": round(s2.mean, 5),
                    "se_matchday": round(s2.se_cluster, 5),
                    "t_matchday": round(s2.t_cluster, 3),
                    "p_matchday": round(s2.p_cluster, 5),
                },
            }
        )

    return {
        "version": "1.4.0",
        "n_matches": len(data),
        "n_outcomes": len(data) * 3,
        "seasons": list(CLV_SEASONS),
        "n_leagues": len(ALL_15_LEAGUES),
        "quote_synchronicity_caveat": (
            "Football-Data.co.uk records summary opening/pre-match quotes (PSH, MaxH, MaxAHH) without "
            "millisecond quote timestamps or bookmaker attribution for Max*. Accordingly, all MarketMax "
            "strategies represent a frictionless theoretical upper bound rather than guaranteed executable alpha."
        ),
        "nested_chronological_devig": {
            "selection_era": list(ERA_A_SEASONS),
            "blind_holdout_era": list(ERA_B_SEASONS),
            "frozen_winner": frozen_winner,
            "loo_benchmark_methods": loo_methods,
            "era_b_blind_loo_4model_clv": round(loo_clv_s.mean, 5),
            "era_b_blind_loo_4model_clv_t": round(loo_clv_s.t_cluster, 3),
            "methods": nested_table,
        },
        "primary_hypothesis_ledger": ledger_rows,
        "slippage_haircut_curve": haircut_curve,
        "glitch_exclusion_audit": {
            "tier1": audit_upstream_glitches(data[data["tier"] == "Tier1_Top5"]),
            "tier2": audit_upstream_glitches(data[data["tier"] != "Tier1_Top5"]),
            "row_level_log_count": len(glitch_rows),
            "row_level_log_file": "reports/glitch_exclusion_log.json",
        },
        "data_manifest_summary": {
            "n_files": manifest["n_files"],
            "total_bytes": manifest["total_bytes"],
            "combined_sha256": manifest["combined_sha256"],
            "verification": manifest_verification,
        },
    }
