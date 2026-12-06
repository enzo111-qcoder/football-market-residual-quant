"""Joint score probability distribution model.

Implements the 4-parameter score distribution model:
1. Total goals: T ~ NB(mu, phi) (or Poisson(mu) when phi < 1e-6)
2. Conditional allocation: H|T ~ Binomial(T, s)
3. Conditional draw tilt on diagonal: exp(delta) applied strictly to (t/2, t/2) for even t,
   renormalized within each total goal slice by analytic normalizer Z_t.

Properties:
- Strictly conserves total goal marginals P(T=t) for all t.
- Supports discrete scores up to MAX_T = 80 (3321 states in lower triangle).
"""

from __future__ import annotations

import math
from typing import Sequence, Tuple

import numpy as np
from scipy.special import comb, gammaln, xlogy
from scipy.stats import nbinom, poisson

# Discrete score support configuration
MAX_T: int = 80
SUPPORT_T: np.ndarray = np.arange(MAX_T + 1)
TRIL_TT, TRIL_HH = np.tril_indices(MAX_T + 1)
TRIL_AA: np.ndarray = TRIL_TT - TRIL_HH
TRIL_DD: np.ndarray = TRIL_HH - TRIL_AA
LOG_COMB: np.ndarray = (
    gammaln(TRIL_TT + 1) - gammaln(TRIL_HH + 1) - gammaln(TRIL_AA + 1)
)


def compute_analytic_zt(t: int, s: float, delta: float) -> float:
    """Compute the exact analytic normalizer Z_t for total goal slice t.

    For even t:
        Z_t = 1 + (exp(delta) - 1) * comb(t, t/2) * (s * (1 - s))^(t/2)
    For odd t:
        Z_t = 1.0

    Parameters
    ----------
    t : int
        Total goal integer t >= 0.
    s : float
        Home goal allocation share in (0, 1).
    delta : float
        Conditional draw tilt parameter.

    Returns
    -------
    float
        Analytic normalizer Z_t.
    """
    if t % 2 == 1:
        return 1.0

    k = t // 2
    c = float(comb(t, k, exact=False))
    prob_mid = c * ((s * (1.0 - s)) ** k)
    return float(1.0 + (math.exp(delta) - 1.0) * prob_mid)


def compute_tail_mass(mu: float, phi: float, max_t: int = MAX_T) -> float:
    """Compute omitted tail probability P(T > max_t).

    Parameters
    ----------
    mu : float
        Mean total goals.
    phi : float
        Overdispersion inverse shape parameter.
    max_t : int
        Truncation threshold (default 80).

    Returns
    -------
    float
        Survival function value P(T > max_t).
    """
    if phi < 1e-6:
        return float(poisson.sf(max_t, mu))
    return float(nbinom.sf(max_t, 1.0 / phi, 1.0 / (1.0 + phi * mu)))


def joint_vector(
    theta: Sequence[float],
    max_t: int = MAX_T,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute the 1D joint score distribution vector on the lower triangle support.

    Parameters
    ----------
    theta : Sequence[float]
        Parameters (mu, s, phi, delta).
    max_t : int
        Maximum total goals (must match precomputed index tables if 80).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (p_norm, total_pmf) where p_norm is length 3321 summing to 1.0,
        and total_pmf is length max_t + 1.
    """
    mu, s, phi, delta = float(theta[0]), float(theta[1]), float(theta[2]), float(theta[3])

    if max_t == MAX_T:
        tt = TRIL_TT
        hh = TRIL_HH
        aa = TRIL_AA
        dd = TRIL_DD
        lc = LOG_COMB
        t_grid = SUPPORT_T
    else:
        t_grid = np.arange(max_t + 1)
        tt, hh = np.tril_indices(max_t + 1)
        aa = tt - hh
        dd = hh - aa
        lc = gammaln(tt + 1) - gammaln(hh + 1) - gammaln(aa + 1)

    if phi < 1e-6:
        total = poisson.pmf(t_grid, mu)
    else:
        total = nbinom.pmf(t_grid, 1.0 / phi, 1.0 / (1.0 + phi * mu))

    cond = np.exp(lc + xlogy(hh, s) + xlogy(aa, 1.0 - s))
    cond *= np.exp(delta * (dd == 0))
    z = np.bincount(tt, weights=cond, minlength=len(t_grid))
    p = total[tt] * cond / z[tt]

    p_sum = float(np.sum(p))
    p_norm = p / p_sum if p_sum > 0.0 else p
    return p_norm, total


def compute_joint_distribution(
    mu: float,
    s: float,
    phi: float,
    delta: float,
    max_t: int = MAX_T,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute full joint score probability matrix and marginal total goals PMF.

    Parameters
    ----------
    mu : float
        Mean total goals.
    s : float
        Home goal allocation share in (0, 1).
    phi : float
        Negative binomial inverse shape overdispersion parameter.
    delta : float
        Conditional draw tilt parameter.
    max_t : int
        Maximum total goals to evaluate (default 80).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        - p_matrix: 2D array of shape (max_t + 1, max_t + 1) where p_matrix[h, a] is P(H=h, A=a).
        - total_pmf: 1D array of shape (max_t + 1,) containing P(T=t).
    """
    p_norm, total = joint_vector([mu, s, phi, delta], max_t=max_t)

    if max_t == MAX_T:
        hh = TRIL_HH
        aa = TRIL_AA
    else:
        tt, hh = np.tril_indices(max_t + 1)
        aa = tt - hh

    p_matrix = np.zeros((max_t + 1, max_t + 1), dtype=float)
    p_matrix[hh, aa] = p_norm

    return p_matrix, total
