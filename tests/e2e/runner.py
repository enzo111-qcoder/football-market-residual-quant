#!/usr/bin/env python3
"""Beijing Single (BeiDan) Multi-Agent E2E Test Suite Runner.

Executes tests across Tiers 1-4 with tier selection, timing, and structured reporting.

Usage:
    /usr/local/bin/python3 tests/e2e/runner.py [--tier {1,2,3,4,all}] [-v] [--report REPORT_PATH]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
E2E_DIR = REPO_ROOT / "tests" / "e2e"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


TIER_FILES = {
    "1": E2E_DIR / "test_tier1_feature.py",
    "2": E2E_DIR / "test_tier2_boundary.py",
    "3": E2E_DIR / "test_tier3_pairwise.py",
    "4": E2E_DIR / "test_tier4_workload.py",
}

TIER_DESCRIPTIONS = {
    "1": "Tier 1: Feature Coverage (R1-R6 Core Features)",
    "2": "Tier 2: Boundary & Corner Cases (Limits, Skews, Violations)",
    "3": "Tier 3: Cross-Feature Combinations & Pairwise Identities",
    "4": "Tier 4: Real-World Scenarios (2026-11-16 & 2026-11-17 Batches)",
}


class ResultCollectorPlugin:
    """Pytest plugin to collect test execution counts and statuses."""

    def __init__(self) -> None:
        self.passed: List[str] = []
        self.failed: List[str] = []
        self.skipped: List[str] = []
        self.errors: List[str] = []

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.when == "call":
            if report.passed:
                self.passed.append(report.nodeid)
            elif report.failed:
                self.failed.append(report.nodeid)
            elif report.skipped:
                self.skipped.append(report.nodeid)
        elif report.when in ("setup", "teardown") and report.skipped:
            self.skipped.append(report.nodeid)
        elif report.failed:
            self.errors.append(report.nodeid)


def run_tier(tier_key: str, verbose: bool = False, fail_fast: bool = False) -> Dict[str, Any]:
    """Execute a single test tier and return structured metrics."""
    test_file = TIER_FILES[tier_key]
    if not test_file.exists():
        return {
            "tier": tier_key,
            "description": TIER_DESCRIPTIONS[tier_key],
            "file": str(test_file),
            "status": "ERROR",
            "error": f"Test file {test_file} does not exist",
            "passed": 0,
            "failed": 0,
            "skipped": 0,
            "duration_sec": 0.0,
        }

    args = [str(test_file)]
    if verbose:
        args.append("-v")
    else:
        args.append("-q")
    if fail_fast:
        args.append("-x")

    collector = ResultCollectorPlugin()
    start_time = time.perf_counter()
    exit_code = pytest.main(args, plugins=[collector])
    elapsed = time.perf_counter() - start_time

    # Deduplicate skipped nodeids from setup vs call
    unique_skipped = list(dict.fromkeys(collector.skipped))
    unique_passed = list(dict.fromkeys(collector.passed))
    unique_failed = list(dict.fromkeys(collector.failed + collector.errors))

    return {
        "tier": tier_key,
        "description": TIER_DESCRIPTIONS[tier_key],
        "file": str(test_file.relative_to(REPO_ROOT)),
        "exit_code": int(exit_code),
        "status": "PASSED" if len(unique_failed) == 0 else "FAILED",
        "passed_count": len(unique_passed),
        "failed_count": len(unique_failed),
        "skipped_count": len(unique_skipped),
        "total_count": len(unique_passed) + len(unique_failed) + len(unique_skipped),
        "duration_sec": round(elapsed, 3),
        "failed_tests": unique_failed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Beijing Single E2E Test Suite Runner")
    parser.add_argument(
        "--tier",
        choices=["1", "2", "3", "4", "all"],
        default="all",
        help="Target test tier to run (default: all)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose test output")
    parser.add_argument("-x", "--fail-fast", action="store_true", help="Stop on first failure")
    parser.add_argument("--report", type=str, default="", help="Path to write JSON test report")

    args = parser.parse_args()

    selected_tiers = ["1", "2", "3", "4"] if args.tier == "all" else [args.tier]

    print("=" * 78)
    print("  BEIJING SINGLE (BEIDAN) MULTI-AGENT E2E TEST SUITE RUNNER")
    print(f"  Target Tiers: {', '.join(selected_tiers)}")
    print(f"  Python: {sys.executable} ({sys.version.split()[0]})")
    print("=" * 78)

    overall_start = time.perf_counter()
    tier_results = []
    total_passed = 0
    total_failed = 0
    total_skipped = 0

    for tier_key in selected_tiers:
        print(f"\n>>> Running {TIER_DESCRIPTIONS[tier_key]}...")
        res = run_tier(tier_key, verbose=args.verbose, fail_fast=args.fail_fast)
        tier_results.append(res)
        total_passed += res.get("passed_count", 0)
        total_failed += res.get("failed_count", 0)
        total_skipped += res.get("skipped_count", 0)

        status_str = "PASS" if res.get("status") == "PASSED" else "FAIL"
        print(f"    [{status_str}] Passed: {res.get('passed_count', 0)}, "
              f"Skipped: {res.get('skipped_count', 0)}, "
              f"Failed: {res.get('failed_count', 0)} ({res.get('duration_sec', 0.0):.2f}s)")

    overall_elapsed = time.perf_counter() - overall_start

    print("\n" + "=" * 78)
    print("  E2E TEST SUITE EXECUTION SUMMARY")
    print("=" * 78)
    print(f"  {'Tier':<8} {'Status':<8} {'Passed':<8} {'Skipped':<8} {'Failed':<8} {'Duration':<10}")
    print("  " + "-" * 56)

    for r in tier_results:
        print(f"  Tier {r['tier']:<3} {r['status']:<8} "
              f"{r.get('passed_count', 0):<8} {r.get('skipped_count', 0):<8} "
              f"{r.get('failed_count', 0):<8} {r.get('duration_sec', 0.0):.2f}s")

    print("  " + "-" * 56)
    print(f"  TOTAL   {'PASSED' if total_failed == 0 else 'FAILED':<8} "
          f"{total_passed:<8} {total_skipped:<8} {total_failed:<8} {overall_elapsed:.2f}s")
    print("=" * 78)

    if total_failed > 0:
        print("\nFailures detected:")
        for r in tier_results:
            for failure in r.get("failed_tests", []):
                print(f"  - {failure}")

    if args.report:
        report_data = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "python": sys.version,
            "overall_status": "PASSED" if total_failed == 0 else "FAILED",
            "total_passed": total_passed,
            "total_failed": total_failed,
            "total_skipped": total_skipped,
            "duration_sec": round(overall_elapsed, 3),
            "tiers": tier_results,
        }
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report_data, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nTest report written to {report_path}")

    return 0 if total_failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
