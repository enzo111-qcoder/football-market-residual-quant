"""Market de-juicing module.

Calculates fair implied probabilities from decimal odds across European (1X2),
Asian Handicap, Over/Under, and BTTS markets using:
- proportional: standard multiplicative normalization
- power: power-law normalization accounting for favourite-longshot bias
- shin: Shin (1993) insider-trading equilibrium normalization
"""

from __future__ import annotations

import math
from typing import Sequence, Union

import numpy as np
from scipy.optimize import brentq


def _validate_and_invert_prices(prices: Sequence[Union[float, int]]) -> np.ndarray:
    """Validate decimal odds (> 1.0 and finite) and return raw implied probabilities."""
    if not prices:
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
    """Compute fair devigged probabilities via proportional normalization."""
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


def devig_odds(
    prices: Sequence[Union[float, int]],
    method: str = "proportional",
) -> np.ndarray:
    """Dispatch de-juicing to the requested method ('proportional', 'power', or 'shin')."""
    if method == "proportional":
        return devig_proportional(prices)
    if method == "power":
        return devig_power(prices)
    if method == "shin":
        return devig_shin(prices)
    raise ValueError(f"Unsupported devig_method: {method!r}")
