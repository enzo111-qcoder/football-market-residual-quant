"""R5 Independent Objective Validation Test Suite: Match Analysis Agent.

Strictly verifies mathematical rigor, convergence, normalization, additivity,
inclusion-exclusion identities, benchmark consistency, and deterministic reproducibility
across all admitted historical matches from the 2026-11-16 and 2026-11-17 batches.

Test Case Matrix:
- TC-MATH-01: Optimizer convergence on all 12 admitted historical matches (status in {1, 2, 3, 4}, success is True).
- TC-MATH-02: Omitted tail mass P(T > 80) < 10^-8 across all fitted models and extreme boundary tests.
- TC-MATH-03: Full support probability sum error |sum P - 1.0| < 10^-10.
- TC-MATH-04: Expected goals additivity: |E[T] - (E[H] + E[A])| < 10^-10.
- TC-MATH-05: Expected goal difference consistency: |E[D] - (E[H] - E[A])| < 10^-10.
- TC-MATH-06: 1X2 closure and marginal match: P(Win) + P(Draw) + P(Loss) == 1.0 within 10^-10.
- TC-MATH-07: BTTS and clean sheet inclusion-exclusion identities: P(CS_H) + P(CS_A) - P(0:0) == P(BTTS No).
- TC-MATH-08: Maximum absolute deviation between model 1X2 and Pinnacle de-juiced 1X2 <= 1.0% (0.0100).
- TC-MATH-09: 100% deterministic reproducibility across multiple runs (delta < 10^-12).
- TC-MATH-10: Exception handling on invalid inputs (types, odds, lines).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import List, Tuple

import pytest

# Ensure src is in sys.path
SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "historical_batches"

from beidan.common.types import CleansedMatchMarket, MatchProbabilityAnalysis  # noqa: E402
from beidan.data_prep.agent import DataPrepAgent  # noqa: E402
from beidan.match_analysis.agent import MatchAnalysisAgent  # noqa: E402
from beidan.match_analysis.devig import (  # noqa: E402
    devig_odds,
    devig_power,
    devig_proportional,
    devig_shin,
)
from beidan.match_analysis.model import (  # noqa: E402
    TRIL_DD,
    compute_analytic_zt,
    compute_joint_distribution,
    compute_tail_mass,
)
from beidan.match_analysis.optimizer import (  # noqa: E402
    compute_constraint_weights,
    settle_line,
    solve_least_squares,
)


@pytest.fixture(scope="module")
def admitted_historical_matches() -> List[Tuple[str, str, CleansedMatchMarket]]:
    """Load and cleanse all admitted historical matches across 2026-11-16 and 2026-11-17 batches.

    Expected: exactly 12 admitted matches (5 from 2026-11-16, 7 from 2026-11-17;
    Finland and Lithuania rejected for missing BTTS).
    """
    dp = DataPrepAgent()
    admitted: List[Tuple[str, str, CleansedMatchMarket]] = []

    for batch_name in ("2026-11-16", "2026-11-17"):
        raw_dir = DATA_DIR / batch_name / "raw"
        if not raw_dir.exists():
            pytest.skip(f"Historical raw data directory not found at {raw_dir}")

        for q_path in sorted(raw_dir.glob("quotes_*.json")):
            if ".meta." in q_path.name:
                continue
            meta_path = q_path.with_suffix(".meta.json")
            if not meta_path.exists():
                continue

            q_data = json.loads(q_path.read_text(encoding="utf-8"))
            m_data = json.loads(meta_path.read_text(encoding="utf-8"))
            cleansed = dp.process_event(
                q_data,
                received_at=m_data.get("received_at_utc"),
                raise_on_error=False,
            )
            if isinstance(cleansed, CleansedMatchMarket):
                admitted.append((batch_name, q_path.name, cleansed))

    return admitted


@pytest.fixture(scope="module")
def analysis_results(
    admitted_historical_matches: List[Tuple[str, str, CleansedMatchMarket]],
) -> List[Tuple[str, str, MatchProbabilityAnalysis]]:
    """Run MatchAnalysisAgent on all admitted historical matches."""
    ma = MatchAnalysisAgent()
    results: List[Tuple[str, str, MatchProbabilityAnalysis]] = []
    for batch_name, fname, cleansed in admitted_historical_matches:
        analysis = ma.analyze(cleansed)
        results.append((batch_name, fname, analysis))
    return results


# ============================================================================
# TC-MATH-01: Optimizer Convergence
# ============================================================================


def test_tc_math_01_optimizer_convergence_all_admitted_matches(
    analysis_results: List[Tuple[str, str, MatchProbabilityAnalysis]],
):
    """TC-MATH-01: Optimizer must successfully converge on all 12 admitted historical matches."""
    assert len(analysis_results) == 12, f"Expected 12 admitted matches, got {len(analysis_results)}"

    for batch, fname, analysis in analysis_results:
        diag = analysis.diagnostics
        assert diag.success is True, f"[{batch}] {fname} ({analysis.match_name}) failed to converge"
        assert diag.weighted_dist >= 0.0
        assert math.isfinite(diag.weighted_dist)
        assert len(diag.all_start_objectives) == 4
        assert all(math.isfinite(obj) for obj in diag.all_start_objectives)

        # Check parameter bounds
        params = analysis.model_params
        assert 0.2 <= params.mu <= 8.0, f"mu out of bounds: {params.mu}"
        assert 0.005 <= params.s <= 0.995, f"s out of bounds: {params.s}"
        assert 0.0 <= params.phi <= 1.0, f"phi out of bounds: {params.phi}"
        assert -2.0 <= params.delta <= 2.0, f"delta out of bounds: {params.delta}"


# ============================================================================
# TC-MATH-02: Omitted Tail Mass Budget
# ============================================================================


def test_tc_math_02_omitted_tail_mass_budget(
    analysis_results: List[Tuple[str, str, MatchProbabilityAnalysis]],
):
    """TC-MATH-02: Truncated tail mass P(T > 80) must be strictly < 10^-8 for all matches."""
    for batch, fname, analysis in analysis_results:
        tail = analysis.diagnostics.tail_mass
        assert tail < 1e-8, f"[{batch}] {fname} tail mass {tail} exceeds 1e-8"
        assert tail >= 0.0

    # Extreme high parameter boundary check: mu = 7.5, phi = 0.01
    tail_extreme = compute_tail_mass(mu=7.5, phi=0.01, max_t=80)
    assert tail_extreme < 1e-8

    # Poisson branch check: mu = 5.0, phi = 0.0
    tail_poisson = compute_tail_mass(mu=5.0, phi=0.0, max_t=80)
    assert tail_poisson < 1e-8


# ============================================================================
# TC-MATH-03: Full Support Probability Sum Normalization
# ============================================================================


def test_tc_math_03_probability_sum_strict_normalization(
    analysis_results: List[Tuple[str, str, MatchProbabilityAnalysis]],
):
    """TC-MATH-03: Full support probability sum error |sum P - 1.0| must be < 10^-10."""
    for batch, fname, analysis in analysis_results:
        err = analysis.diagnostics.norm_error
        assert err < 1e-10, f"[{batch}] {fname} normalization error {err} exceeds 1e-10"

        # Direct sum verification on full joint distribution
        full_sum = sum(analysis.full_joint_distribution.values())
        assert abs(full_sum - 1.0) < 1e-10

        # Direct sum verification on 2D joint array
        p_matrix, _ = compute_joint_distribution(
            mu=analysis.model_params.mu,
            s=analysis.model_params.s,
            phi=analysis.model_params.phi,
            delta=analysis.model_params.delta,
            max_t=80,
        )
        assert abs(p_matrix.sum() - 1.0) < 1e-10


# ============================================================================
# TC-MATH-04: Expected Goals Additivity
# ============================================================================


def test_tc_math_04_expected_goals_additivity(
    analysis_results: List[Tuple[str, str, MatchProbabilityAnalysis]],
):
    """TC-MATH-04: Expected total goals must equal home + away expected goals (|E[T] - (E[H] + E[A])| < 10^-10)."""
    for batch, fname, analysis in analysis_results:
        eg = analysis.expected_goals
        diff = abs(eg.total - (eg.home + eg.away))
        assert diff < 1e-10, f"[{batch}] {fname} additivity error {diff} exceeds 10^-10"
        assert eg.home > 0.0
        assert eg.away > 0.0
        assert eg.total > 0.0


# ============================================================================
# TC-MATH-05: Expected Goal Difference Consistency
# ============================================================================


def test_tc_math_05_expected_goal_diff_consistency(
    analysis_results: List[Tuple[str, str, MatchProbabilityAnalysis]],
):
    """TC-MATH-05: Expected net goal diff must equal E[H] - E[A] (|E[D] - (E[H] - E[A])| < 10^-10)."""
    for batch, fname, analysis in analysis_results:
        eg = analysis.expected_goals
        diff = abs(eg.diff - (eg.home - eg.away))
        assert diff < 1e-10, f"[{batch}] {fname} diff error {diff} exceeds 10^-10"


# ============================================================================
# TC-MATH-06: 1X2 Closure & Marginal Match
# ============================================================================


def test_tc_math_06_1x2_closure_and_marginal_match(
    analysis_results: List[Tuple[str, str, MatchProbabilityAnalysis]],
):
    """TC-MATH-06: P(Win) + P(Draw) + P(Loss) == 1.0 and matches net goal difference marginals."""
    for batch, fname, analysis in analysis_results:
        p_1x2 = analysis.derived_1x2
        total_p = p_1x2["H"] + p_1x2["D"] + p_1x2["A"]
        assert abs(total_p - 1.0) < 1e-10

        # Marginal verification from full joint distribution
        dist = analysis.full_joint_distribution
        p_h_direct = sum(prob for (h, a), prob in dist.items() if h > a)
        p_d_direct = sum(prob for (h, a), prob in dist.items() if h == a)
        p_a_direct = sum(prob for (h, a), prob in dist.items() if h < a)

        assert abs(p_1x2["H"] - p_h_direct) < 1e-10
        assert abs(p_1x2["D"] - p_d_direct) < 1e-10
        assert abs(p_1x2["A"] - p_a_direct) < 1e-10


# ============================================================================
# TC-MATH-07: BTTS & Clean Sheet Inclusion-Exclusion Identities
# ============================================================================


def test_tc_math_07_btts_clean_sheet_inclusion_exclusion(
    analysis_results: List[Tuple[str, str, MatchProbabilityAnalysis]],
):
    """TC-MATH-07: Verifies BTTS and Clean Sheet set-theoretic inclusion-exclusion identities."""
    for batch, fname, analysis in analysis_results:
        dist = analysis.full_joint_distribution
        btts_yes = analysis.derived_btts["yes"]
        btts_no = analysis.derived_btts["no"]

        # Closure
        assert abs(btts_yes + btts_no - 1.0) < 1e-10

        # Clean sheet definitions
        p_cs_h = sum(prob for (h, a), prob in dist.items() if a == 0)
        p_cs_a = sum(prob for (h, a), prob in dist.items() if h == 0)
        p_0_0 = dist.get((0, 0), 0.0)

        p_win_nil_h = sum(prob for (h, a), prob in dist.items() if h > 0 and a == 0)
        p_win_nil_a = sum(prob for (h, a), prob in dist.items() if a > 0 and h == 0)

        # Identity 1: P(CS_H) + P(CS_A) - P(0:0) == P(BTTS No)
        id1 = abs(p_cs_h + p_cs_a - p_0_0 - btts_no)
        assert id1 < 1e-10, f"Identity 1 violation: {id1}"

        # Identity 2: P(Home Win to Nil) + P(Away Win to Nil) + P(0:0) == P(BTTS No)
        id2 = abs(p_win_nil_h + p_win_nil_a + p_0_0 - btts_no)
        assert id2 < 1e-10, f"Identity 2 violation: {id2}"

        # Identity 3: Four scoring modes partition full space
        # Mode: None (0:0), Home Only (h>0, a=0), Away Only (h=0, a>0), Both (h>0, a>0)
        id3 = abs(p_0_0 + p_win_nil_h + p_win_nil_a + btts_yes - 1.0)
        assert id3 < 1e-10, f"Identity 3 violation: {id3}"


# ============================================================================
# TC-MATH-08: Benchmark Deviation Bounds
# ============================================================================


def test_tc_math_08_benchmark_deviation_bounds(
    analysis_results: List[Tuple[str, str, MatchProbabilityAnalysis]],
):
    """TC-MATH-08: Maximum absolute 1X2 deviation vs Pinnacle de-juiced odds must be <= 1.0% (0.0100)."""
    max_dev_20261117 = 0.0

    for batch, fname, analysis in analysis_results:
        dev_pp = analysis.diagnostics.max_euro_dev_pp
        assert dev_pp <= 1.0, f"[{batch}] {fname} dev {dev_pp}pp exceeds 1.0pp"

        if batch == "2026-11-17":
            if dev_pp > max_dev_20261117:
                max_dev_20261117 = dev_pp

    # New default (shin + liquidity) satisfies the <= 1.0 pp contract (0.9333 pp on 2026-11-17)
    assert max_dev_20261117 <= 1.0, f"2026-11-17 max dev {max_dev_20261117}pp exceeds 1.0pp"


# ============================================================================
# TC-MATH-09: 100% Deterministic Reproducibility
# ============================================================================


def test_tc_math_09_deterministic_reproducibility(
    admitted_historical_matches: List[Tuple[str, str, CleansedMatchMarket]],
):
    """TC-MATH-09: Repeated runs on the same input must produce bit-level identical parameters and probabilities."""
    ma = MatchAnalysisAgent()

    for batch, fname, cleansed in admitted_historical_matches:
        run1 = ma.analyze(cleansed)
        run2 = ma.analyze(cleansed)

        # Model parameters
        assert abs(run1.model_params.mu - run2.model_params.mu) < 1e-12
        assert abs(run1.model_params.s - run2.model_params.s) < 1e-12
        assert abs(run1.model_params.phi - run2.model_params.phi) < 1e-12
        assert abs(run1.model_params.delta - run2.model_params.delta) < 1e-12

        # Objectives and diagnostics
        assert abs(run1.diagnostics.weighted_dist - run2.diagnostics.weighted_dist) < 1e-12
        assert abs(run1.diagnostics.max_euro_dev_pp - run2.diagnostics.max_euro_dev_pp) < 1e-12

        # 1X2 probabilities
        for k in ("H", "D", "A"):
            assert abs(run1.derived_1x2[k] - run2.derived_1x2[k]) < 1e-12

        # Total goals probabilities
        for k in range(8):
            assert abs(run1.derived_total_goals[k] - run2.derived_total_goals[k]) < 1e-12


# ============================================================================
# TC-MATH-10: Exception Handling on Invalid Inputs
# ============================================================================


def test_tc_math_10_exception_handling():
    """TC-MATH-10: Verifies robust exception raising on invalid inputs across all submodules."""
    ma = MatchAnalysisAgent()

    # 1. Invalid input type to agent.analyze
    with pytest.raises(TypeError):
        ma.analyze({"not": "a_cleansed_match"})  # type: ignore

    # 2. Invalid odds for devig_proportional
    with pytest.raises(ValueError):
        devig_proportional([])  # Empty

    with pytest.raises(ValueError):
        devig_proportional([1.00, 2.50])  # price <= 1.0

    with pytest.raises(ValueError):
        devig_proportional([float("inf"), 2.50])  # Non-finite

    with pytest.raises(ValueError):
        devig_proportional([float("nan"), 2.50])  # NaN

    # 3. Invalid handicap / total line (not quarter step)
    with pytest.raises(ValueError):
        settle_line(TRIL_DD, line=0.33, kind="AH")

    # 4. Invalid kind for settle_line
    with pytest.raises(ValueError):
        settle_line(TRIL_DD, line=1.0, kind="INVALID")

    # 5. Empty constraints to solver
    with pytest.raises(ValueError):
        solve_least_squares(constraints=[], group_counts={})

    # 6. Analytic Z_t identity verification against direct sum
    for t in (0, 1, 2, 4, 6, 8, 10):
        for s in (0.3, 0.5, 0.7):
            for delta in (-0.5, 0.0, 0.4):
                analytic = compute_analytic_zt(t, s, delta)
                direct = sum(
                    math.comb(t, j) * (s ** j) * ((1.0 - s) ** (t - j)) * (math.exp(delta) if 2 * j == t else 1.0)
                    for j in range(t + 1)
                )
                assert abs(analytic - direct) < 1e-12


def test_tc_math_11_ou_liquidity_weighting(
    admitted_historical_matches: List[Tuple[str, str, CleansedMatchMarket]],
):
    """TC-MATH-11: OU liquidity weighting preserves group norm, prioritizes 50/50 lines, and converges cleanly."""
    sample_constraints = [
        {"group": "EU", "q": 0.5},
        {"group": "EU", "q": 0.3},
        {"group": "EU", "q": 0.2},
        {"group": "OU", "q": 0.50},
        {"group": "OU", "q": 0.15},
        {"group": "BTTS", "q": 0.55},
    ]
    counts = {"EU": 3, "OU": 2, "BTTS": 1}

    w_liq = compute_constraint_weights(sample_constraints, counts, ou_weighting="liquidity")
    # Near-50/50 OU line (q=0.50) must outweigh tail OU line (q=0.15)
    assert w_liq[3] > w_liq[4]
    # Total squared OU weight stays normalized to 1.0 when ou_weight_mult=1.0
    assert abs((w_liq[3] ** 2 + w_liq[4] ** 2) - 1.0) < 1e-12

    with pytest.raises(ValueError):
        MatchAnalysisAgent(ou_weighting="invalid_mode")

    ma_liq = MatchAnalysisAgent(ou_weighting="liquidity", ou_weight_mult=1.5, btts_weight_mult=0.5)
    for batch, fname, cleansed in admitted_historical_matches:
        res = ma_liq.analyze(cleansed)
        assert res.diagnostics.success, f"[{batch}] {fname} failed convergence"
        assert res.diagnostics.norm_error < 1e-10
        assert res.diagnostics.max_euro_dev_pp <= 1.0


def test_tc_math_12_power_and_shin_devigging(
    admitted_historical_matches: List[Tuple[str, str, CleansedMatchMarket]],
):
    """TC-MATH-12: Power and Shin devigging sum to 1.0, adjust favourite-longshot bias, and converge cleanly."""
    odds_asymmetric = [1.25, 4.50]  # Strong favorite vs longshot
    q_prop = devig_proportional(odds_asymmetric)
    q_pow = devig_power(odds_asymmetric)
    q_shin = devig_shin(odds_asymmetric)

    for q in (q_prop, q_pow, q_shin):
        assert abs(float(q.sum()) - 1.0) < 1e-12
        assert all(0.0 < float(v) < 1.0 for v in q)

    # Power & Shin adjust for favourite-longshot bias (higher favorite prob, lower longshot prob)
    assert q_pow[0] > q_prop[0]
    assert q_shin[0] > q_prop[0]
    assert q_pow[1] < q_prop[1]
    assert q_shin[1] < q_prop[1]

    with pytest.raises(ValueError):
        devig_odds([1.8, 2.1], method="unknown")

    with pytest.raises(ValueError):
        MatchAnalysisAgent(devig_method="unknown")

    for method in ("power", "shin"):
        ma_dev = MatchAnalysisAgent(ou_weighting="liquidity", devig_method=method)
        for batch, fname, cleansed in admitted_historical_matches:
            res = ma_dev.analyze(cleansed)
            assert res.diagnostics.success, f"[{batch}] {fname} ({method}) failed convergence"
            assert res.diagnostics.norm_error < 1e-10
            assert res.diagnostics.max_euro_dev_pp <= 1.0
