"""Market de-juicing module.

Calculates fair implied probabilities from decimal odds across European (1X2),
Asian Handicap, Over/Under, and BTTS markets using five canonical models:
- proportional: standard multiplicative normalization (equal % vig)
- shin: Shin (1993) insider-trading equilibrium normalization
- odds_ratio: Cheung (2015) / Clarke et al. (2017) constant log-odds shift
- power: power-law normalization (sum q_i^k = 1) for favorite-longshot bias
- additive: equal-margin / Buchdahl MWPO linear probability subtraction
"""

from __future__ import annotations

import math
from typing import Sequence, Union

import numpy as np
from scipy.optimize import brentq


def _validate_and_invert_prices(prices: Sequence[Union[float, int]]) -> np.ndarray:
    """Validate decimal odds (> 1.0 and finite) and return raw implied probabilities."""
    if len(prices) == 0:
        raise ValueError("Prices sequence cannot be empty for devigging")

    arr = np.asarray(prices, dtype=float)

    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Prices must all be finite numbers, got {prices}")

    if np.any(arr <= 1.0):
        raise ValueError(f"Decimal odds must strictly exceed 1.0, got {prices}")

    inv = 1.0 / arr
    total_inv = float(np.sum(inv))
    if total_inv <= 0.0 or not math.isfinite(total_inv):
        raise ValueError(f"Invalid sum of inverted odds: {total_inv}")
    return inv


def devig_proportional(prices: Sequence[Union[float, int]]) -> np.ndarray:
    """Compute fair devigged probabilities via proportional (multiplicative) normalization."""
    inv = _validate_and_invert_prices(prices)
    return inv / float(np.sum(inv))


def devig_power(prices: Sequence[Union[float, int]]) -> np.ndarray:
    """Compute fair devigged probabilities via power-law normalization.

    Solves sum_i (1 / O_i)^k = 1 for k > 0 when overround > 1.0.
    Falls back to proportional normalization if overround <= 1.0.
    """
    inv = _validate_and_invert_prices(prices)
    total_inv = float(np.sum(inv))
    if abs(total_inv - 1.0) < 1e-12 or total_inv < 1.0:
        return inv / total_inv

    def f(k: float) -> float:
        return float(np.sum(np.power(inv, k)) - 1.0)

    k_upper = 20.0
    while f(k_upper) > 0.0 and k_upper < 1e4:
        k_upper *= 2.0

    k_star = float(brentq(f, 1.0, k_upper, xtol=1e-12))
    probs = np.power(inv, k_star)
    return probs / float(np.sum(probs))


def devig_shin(prices: Sequence[Union[float, int]]) -> np.ndarray:
    """Compute fair devigged probabilities via Shin (1993) insider-trading model.

    Solves sum_i q_i(z) = 1 for insider fraction z in [0, 1).
    Falls back to proportional normalization if overround <= 1.0.
    """
    inv = _validate_and_invert_prices(prices)
    total_inv = float(np.sum(inv))
    if abs(total_inv - 1.0) < 1e-12 or total_inv < 1.0:
        return inv / total_inv

    def shin_probs(z: float) -> np.ndarray:
        disc = np.sqrt(z * z + 4.0 * (1.0 - z) * (inv * inv) / total_inv)
        return (disc - z) / (2.0 * (1.0 - z))

    def f(z: float) -> float:
        return float(np.sum(shin_probs(z)) - 1.0)

    if f(0.0) <= 0.0:
        return inv / total_inv

    z_star = float(brentq(f, 0.0, 1.0 - 1e-9, xtol=1e-12))
    probs = shin_probs(z_star)
    return probs / float(np.sum(probs))


def devig_odds_ratio(prices: Sequence[Union[float, int]]) -> np.ndarray:
    """Compute fair devigged probabilities via the Odds Ratio / constant log-odds shift model.

    Solves sum_i q_i / (c + q_i * (1 - c)) = 1 for c > 1 (Cheung 2015 / Clarke et al. 2017).
    Falls back to proportional normalization if overround <= 1.0.
    """
    inv = _validate_and_invert_prices(prices)
    total_inv = float(np.sum(inv))
    if abs(total_inv - 1.0) < 1e-12 or total_inv < 1.0:
        return inv / total_inv

    def f(c: float) -> float:
        return float(np.sum(inv / (c + inv * (1.0 - c))) - 1.0)

    c_upper = 2.0
    while f(c_upper) > 0.0 and c_upper < 1e6:
        c_upper *= 2.0

    c_star = float(brentq(f, 1.0, c_upper, xtol=1e-12))
    probs = inv / (c_star + inv * (1.0 - c_star))
    return probs / float(np.sum(probs))


def devig_additive(prices: Sequence[Union[float, int]]) -> np.ndarray:
    """Compute fair devigged probabilities via Equal-Margin / Buchdahl MWPO subtraction.

    Subtracts (overround - 1) / n equally from each implied probability (equivalent to
    allocating effective vig proportionally to decimal odds), with a safe floor for
    extreme longshots where 1 / O_i <= margin / n.
    """
    inv = _validate_and_invert_prices(prices)
    total_inv = float(np.sum(inv))
    if abs(total_inv - 1.0) < 1e-12 or total_inv < 1.0:
        return inv / total_inv

    margin = total_inv - 1.0
    probs = inv - margin / float(len(inv))
    if np.all(probs > 1e-6):
        return probs / float(np.sum(probs))
    probs = np.maximum(probs, 1e-4)
    return probs / float(np.sum(probs))


def devig_odds(
    prices: Sequence[Union[float, int]],
    method: str = "proportional",
) -> np.ndarray:
    """Dispatch de-juicing to the requested method."""
    if method == "proportional":
        return devig_proportional(prices)
    if method == "power":
        return devig_power(prices)
    if method == "shin":
        return devig_shin(prices)
    if method == "odds_ratio":
        return devig_odds_ratio(prices)
    if method in ("additive", "additive_mwpo"):
        return devig_additive(prices)
    raise ValueError(f"Unsupported devig_method: {method!r}")
