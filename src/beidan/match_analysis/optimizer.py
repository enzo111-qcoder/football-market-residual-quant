"""Optimization solver module for joint score distribution.

Implements SciPy least_squares TRF optimization with:
1. Multi-market equal weighting (1 / sqrt(n_g)) across EU, AH, OU, and BTTS.
2. Deterministic L2 regularization 10^-6 * (phi^2 + delta^2) (0.001 * phi, 0.001 * delta in residuals).
3. 4 fixed multi-starts within bounds [0.2, 8.0] x [0.005, 0.995] x [0.0, 1.0] x [-2.0, 2.0].
4. Shallow AH line filtering (|line| <= 0.5).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy.optimize import least_squares

from beidan.common.types import CleansedMatchMarket, QuoteLeg
from beidan.match_analysis.devig import devig_odds
from beidan.match_analysis.model import (
    TRIL_AA,
    TRIL_DD,
    TRIL_HH,
    TRIL_TT,
    joint_vector,
)

# Standard parameter bounds
LOWER_BOUNDS_NB: List[float] = [0.2, 0.005, 0.0, -2.0]
UPPER_BOUNDS_NB: List[float] = [8.0, 0.995, 1.0, 2.0]

LOWER_BOUNDS_POISSON: List[float] = [0.2, 0.005]
UPPER_BOUNDS_POISSON: List[float] = [8.0, 0.995]

# Deterministic multi-starts
MULTI_STARTS_NB: List[List[float]] = [
    [2.7, 0.50, 0.05, 0.0],
    [3.2, 0.80, 0.10, 0.2],
    [3.2, 0.20, 0.10, 0.2],
    [2.2, 0.50, 0.30, -0.2],
]

MULTI_STARTS_POISSON: List[List[float]] = [
    [2.7, 0.50],
    [3.2, 0.80],
    [3.2, 0.20],
]


def build_residual_weights(group_counts: Dict[str, int]) -> Dict[str, float]:
    """Compute equal family residual weights 1 / sqrt(n_g) for each market group.

    Ensures that the total squared error weight sum_c w_c^2 for each family equals 1.0:
        sum_{c in g} (1 / sqrt(n_g))^2 = sum_{c in g} (1 / n_g) = 1.0

    Parameters
    ----------
    group_counts : dict[str, int]
        Mapping of market group name to number of retained constraints.

    Returns
    -------
    dict[str, float]
        Mapping of market group name to per-constraint residual weight.
    """
    weights: Dict[str, float] = {}
    for group, count in group_counts.items():
        if count > 0:
            weights[group] = 1.0 / math.sqrt(count)
        else:
            weights[group] = 0.0
    return weights


def settle_line(
    values: np.ndarray,
    line: float,
    kind: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute win and loss indicator settlement weights for a handicap or total line.

    Supports integer, half, and quarter lines (0.25 steps):
    - For whole or half lines (2L integer): single evaluation z.
    - For quarter lines (2L non-integer): splits into adjacent half lines with 0.5 weight each.

    Parameters
    ----------
    values : np.ndarray
        Evaluation vector (goal difference dd for AH, total goals tt for OU).
    line : float
        Line point (must be integer multiple of 0.25).
    kind : str
        Market kind: 'AH' (values + line) or 'OU' (values - line).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (win_weights, loss_weights) vectors over the score support.
    """
    if abs(line * 4.0 - round(line * 4.0)) >= 1e-9:
        raise ValueError(f"Line {line} is not a valid quarter-goal multiple")

    if abs(line * 2.0 - round(line * 2.0)) < 1e-9:
        sub_lines = [line]
    else:
        sub_lines = [math.floor(line * 2.0) / 2.0, math.ceil(line * 2.0) / 2.0]

    if kind == "AH":
        z_arrays = [values + x for x in sub_lines]
    elif kind == "OU":
        z_arrays = [values - x for x in sub_lines]
    else:
        raise ValueError(f"Unsupported settlement market kind: {kind}")

    z = np.array(z_arrays)
    win = (z > 1e-9).mean(axis=0)
    loss = (z < -1e-9).mean(axis=0)
    return win, loss


def extract_market_constraints(
    cleansed: CleansedMatchMarket,
    devig_method: str = "shin",
) -> Tuple[List[Dict[str, Any]], Dict[str, int], np.ndarray]:
    """Extract optimization constraints and fair de-juiced probabilities from cleansed market.

    Filters shallow AH lines (|line| <= 0.5) to avoid double-counting 1X2 information.

    Parameters
    ----------
    cleansed : CleansedMatchMarket
        Cleansed and validated match market object.
    devig_method : str
        De-juicing method: 'proportional' (frozen default), 'power', or 'shin'.

    Returns
    -------
    tuple[list[dict], dict[str, int], np.ndarray]
        - constraints: list of constraint dictionaries with keys:
          'group', 'label', 'q', 'w', 'l'
        - group_counts: counts of constraints per market group
        - euq: 3-element array of devigged European 1X2 probabilities (H, D, A)
    """
    constraints: List[Dict[str, Any]] = []

    # 1. European 1X2 (h2h)
    h2h_map = {q.outcome: q.price for q in cleansed.h2h_quotes}
    eu_prices = [h2h_map[cleansed.home_team], h2h_map["Draw"], h2h_map[cleansed.away_team]]
    euq = devig_odds(eu_prices, method=devig_method)

    for name, mask, q in zip(["H", "D", "A"], [TRIL_DD > 0, TRIL_DD == 0, TRIL_DD < 0], euq):
        constraints.append({
            "group": "EU",
            "label": name,
            "q": float(q),
            "w": mask.astype(float),
            "l": (~mask).astype(float),
        })

    # 2. Asian Handicap (AH)
    # Group paired legs by line
    ah_lines: Dict[float, Dict[str, QuoteLeg]] = {}
    for leg in cleansed.spread_quotes:
        if leg.point is None:
            continue
        line_val = round(float(leg.point), 4)
        if leg.outcome == cleansed.home_team:
            ah_lines.setdefault(line_val, {})["home"] = leg
        elif leg.outcome == cleansed.away_team:
            # Home perspective point is -away_point
            home_pt = round(-line_val, 4)
            ah_lines.setdefault(home_pt, {})["away"] = leg

    for line in sorted(ah_lines.keys()):
        pair = ah_lines[line]
        if "home" not in pair or "away" not in pair:
            continue
        # Filter shallow AH lines (|L| <= 0.5)
        if abs(line) <= 0.5 or pair["home"].is_shallow:
            continue

        q_ah = devig_odds([pair["home"].price, pair["away"].price], method=devig_method)[0]
        win_w, loss_w = settle_line(TRIL_DD, line, "AH")
        constraints.append({
            "group": "AH",
            "label": f"AH:{line:g}",
            "q": float(q_ah),
            "w": win_w,
            "l": loss_w,
        })

    # 3. Over / Under (OU)
    ou_lines: Dict[float, Dict[str, QuoteLeg]] = {}
    for leg in cleansed.total_quotes:
        if leg.point is None:
            continue
        line_val = round(float(leg.point), 4)
        if leg.outcome == "Over":
            ou_lines.setdefault(line_val, {})["over"] = leg
        elif leg.outcome == "Under":
            ou_lines.setdefault(line_val, {})["under"] = leg

    for line in sorted(ou_lines.keys()):
        pair = ou_lines[line]
        if "over" not in pair or "under" not in pair:
            continue

        q_ou = devig_odds([pair["over"].price, pair["under"].price], method=devig_method)[0]
        win_w, loss_w = settle_line(TRIL_TT, line, "OU")
        constraints.append({
            "group": "OU",
            "label": f"OU:{line:g}",
            "q": float(q_ou),
            "w": win_w,
            "l": loss_w,
        })

    # 4. BTTS
    btts_map = {q.outcome: q.price for q in cleansed.btts_quotes}
    if "Yes" in btts_map and "No" in btts_map:
        q_btts = devig_odds([btts_map["Yes"], btts_map["No"]], method=devig_method)[0]
        mask = (TRIL_HH > 0) & (TRIL_AA > 0)
        constraints.append({
            "group": "BTTS",
            "label": "BTTS:Yes",
            "q": float(q_btts),
            "w": mask.astype(float),
            "l": (~mask).astype(float),
        })

    group_counts = {
        g: sum(1 for c in constraints if c["group"] == g)
        for g in {c["group"] for c in constraints}
    }

    return constraints, group_counts, euq


def compute_constraint_weights(
    constraints: Sequence[Dict[str, Any]],
    group_counts: Dict[str, int],
    ou_weighting: str = "liquidity",
    ou_weight_mult: float = 1.0,
    btts_weight_mult: float = 1.0,
    eu_weight_mult: float = 1.0,
) -> np.ndarray:
    """Compute per-constraint residual weights across market groups.

    When ``ou_weighting == 'equal'`` and multipliers are 1.0, every group sums
    to squared weight 1.0 with uniform 1 / sqrt(n_g) per constraint.
    When ``ou_weighting == 'liquidity'``, OU lines are weighted proportionally to
    ``sqrt(q * (1 - q))`` so near-50/50 main lines dominate extreme tail lines
    while preserving total squared OU group weight (``ou_weight_mult ** 2``).
    """
    if ou_weighting not in ("equal", "liquidity"):
        raise ValueError(f"Unsupported ou_weighting: {ou_weighting!r}")
    if ou_weight_mult <= 0.0 or btts_weight_mult <= 0.0 or eu_weight_mult <= 0.0:
        raise ValueError("Weight multipliers must be strictly positive")

    base_weights = build_residual_weights(group_counts)
    weights = np.array([base_weights[c["group"]] for c in constraints], dtype=float)

    if ou_weighting == "liquidity":
        ou_indices = [idx for idx, c in enumerate(constraints) if c["group"] == "OU"]
        if ou_indices:
            scores = np.array(
                [max(float(constraints[i]["q"]) * (1.0 - float(constraints[i]["q"])), 1e-4) for i in ou_indices],
                dtype=float,
            )
            norm_sq = scores / float(np.sum(scores))
            for idx, w_sq in zip(ou_indices, norm_sq):
                weights[idx] = math.sqrt(float(w_sq))

    for idx, c in enumerate(constraints):
        grp = c["group"]
        if grp == "EU" and eu_weight_mult != 1.0:
            weights[idx] *= eu_weight_mult
        elif grp == "OU" and ou_weight_mult != 1.0:
            weights[idx] *= ou_weight_mult
        elif grp == "BTTS" and btts_weight_mult != 1.0:
            weights[idx] *= btts_weight_mult

    return weights


def solve_least_squares(
    constraints: List[Dict[str, Any]],
    group_counts: Dict[str, int],
    family: str = "nb_draw_tilt",
    eu_weight_mult: float = 1.0,
    ou_weighting: str = "liquidity",
    ou_weight_mult: float = 1.0,
    btts_weight_mult: float = 1.0,
) -> Tuple[np.ndarray, Any, List[float]]:
    """Solve for optimal joint score model parameters via TRF least squares.

    Parameters
    ----------
    constraints : list[dict]
        Market constraints from extract_market_constraints.
    group_counts : dict[str, int]
        Constraint count per group.
    family : str
        'nb_draw_tilt' (4 parameters) or 'poisson' (2 parameters).
    eu_weight_mult : float
        Optional scaling factor for European 1X2 market group residuals (default 1.0).
    ou_weighting : str
        Weighting scheme within OU group: 'equal' (frozen default) or 'liquidity'.
    ou_weight_mult : float
        Optional scaling factor for OU market group residuals (default 1.0).
    btts_weight_mult : float
        Optional scaling factor for BTTS market group residuals (default 1.0).

    Returns
    -------
    tuple[np.ndarray, OptimizeResult, list[float]]
        (best_theta_4d, best_fit_result, all_start_objectives)
    """
    if not constraints:
        raise ValueError("Cannot optimize with zero market constraints")

    W = np.array([c["w"] for c in constraints], dtype=float)
    L = np.array([c["l"] for c in constraints], dtype=float)
    q = np.array([c["q"] for c in constraints], dtype=float)

    weights = compute_constraint_weights(
        constraints=constraints,
        group_counts=group_counts,
        ou_weighting=ou_weighting,
        ou_weight_mult=ou_weight_mult,
        btts_weight_mult=btts_weight_mult,
        eu_weight_mult=eu_weight_mult,
    )


    def expand(x: Sequence[float]) -> List[float]:
        if family == "poisson":
            return [float(x[0]), float(x[1]), 0.0, 0.0]
        return [float(v) for v in x]

    def residual_fn(x: Sequence[float]) -> np.ndarray:
        theta = expand(x)
        p, _ = joint_vector(theta)
        win = W @ p
        loss = L @ p
        denom = win + loss
        pred = np.where(denom > 1e-12, win / denom, 0.5)
        quote_diff = (pred - q) * weights

        if family == "poisson":
            return quote_diff
        # Deterministic regularization 10^-6 * (phi^2 + delta^2)
        # Residual entries: 0.001 * phi and 0.001 * delta
        return np.r_[quote_diff, 0.001 * theta[2], 0.001 * theta[3]]

    if family == "poisson":
        lower = LOWER_BOUNDS_POISSON
        upper = UPPER_BOUNDS_POISSON
        starts = MULTI_STARTS_POISSON
    else:
        lower = LOWER_BOUNDS_NB
        upper = UPPER_BOUNDS_NB
        starts = MULTI_STARTS_NB

    fits = []
    start_objectives = []
    for x0 in starts:
        fit = least_squares(
            residual_fn,
            x0,
            bounds=(lower, upper),
            method="trf",
            xtol=1e-11,
            ftol=1e-11,
            gtol=1e-11,
            max_nfev=350,
        )
        fits.append(fit)
        obj_val = float(np.dot(fit.fun, fit.fun))
        start_objectives.append(obj_val)

    best = min(fits, key=lambda f: float(np.dot(f.fun, f.fun)))

    if not best.success or best.status not in (1, 2, 3, 4):
        raise RuntimeError(
            f"Optimization failed to converge: success={best.success}, "
            f"status={best.status}, message={best.message}"
        )

    best_theta = np.array(expand(best.x), dtype=float)
    return best_theta, best, start_objectives
