"""Unit tests for v1.2 5-Method De-Vigging models & calibration metrics."""

from __future__ import annotations

import numpy as np
import pytest

from beidan.features.devig_benchmark import DEVIG_METHODS, compute_calibration_metrics
from beidan.match_analysis.devig import (
    devig_additive,
    devig_odds,
    devig_odds_ratio,
    devig_power,
    devig_proportional,
    devig_shin,
)


def test_all_five_devig_methods_normalize_and_accept_numpy_arrays() -> None:
    odds_arr = np.array([1.35, 5.20, 9.50], dtype=float)
    for method in DEVIG_METHODS:
        probs = devig_odds(odds_arr, method=method)
        assert probs.shape == (3,)
        assert np.all(probs > 0.0) and np.all(probs < 1.0)
        assert float(np.sum(probs)) == pytest.approx(1.0, abs=1e-12)


def test_favorite_longshot_penalty_ordering_on_asymmetric_1x2() -> None:
    # Strong home favorite vs longshot away team with ~5% overround
    odds = [1.28, 5.80, 11.50]
    p_prop = devig_proportional(odds)
    p_or = devig_odds_ratio(odds)
    p_shin = devig_shin(odds)
    p_pow = devig_power(odds)
    p_add = devig_additive(odds)

    # Favorite probability increases as favorite-longshot bias adjustment strengthens
    assert p_prop[0] < p_or[0] < p_pow[0]
    assert p_prop[0] < p_shin[0] < p_pow[0]
    assert p_prop[0] < p_add[0]

    # Longshot probability strictly decreases under non-proportional models
    assert p_prop[2] > p_or[2] > p_pow[2]
    assert p_prop[2] > p_shin[2] > p_pow[2]
    assert p_prop[2] > p_add[2]


def test_symmetric_two_way_markets_converge_across_all_methods() -> None:
    # On symmetric 2-way Asian Handicap / O/U lines, all 5 methods yield 50/50
    odds = [1.95, 1.95]
    for method in DEVIG_METHODS:
        p = devig_odds(odds, method=method)
        assert p[0] == pytest.approx(0.5, abs=1e-12)
        assert p[1] == pytest.approx(0.5, abs=1e-12)


def test_extreme_longshot_additive_floor_never_produces_negative_prob() -> None:
    # 50.0 longshot where 1/50 = 0.02 < margin/3 (~0.025)
    odds = [1.10, 10.0, 50.0]
    p_add = devig_additive(odds)
    assert np.all(p_add > 0.0)
    assert float(np.sum(p_add)) == pytest.approx(1.0, abs=1e-12)


def test_compute_calibration_metrics_exact_perfect_and_uniform() -> None:
    probs = np.array([[0.8, 0.1, 0.1], [0.8, 0.1, 0.1], [0.1, 0.1, 0.8], [0.1, 0.1, 0.8]])
    y = np.array([0, 0, 2, 2])
    m = compute_calibration_metrics(probs, y)
    assert m["n_matches"] == 4
    assert m["n_outcomes"] == 12
    assert m["log_loss"] == pytest.approx(-np.log(0.8), abs=1e-4)
    assert m["brier_score"] == pytest.approx((0.2**2 + 0.1**2 + 0.1**2), abs=1e-4)
    assert m["ece_10bin_pp"] > 0.0
