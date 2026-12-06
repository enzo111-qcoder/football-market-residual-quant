"""Beijing Single (BeiDan) Match Analysis package.

Implements the objective joint score probability distribution fitting agent,
Negative Binomial with conditional draw tilt model, proportional market devigging,
and SciPy least_squares TRF optimization.
"""

from beidan.match_analysis.agent import MatchAnalysisAgent
from beidan.match_analysis.devig import devig_proportional
from beidan.match_analysis.model import (
    MAX_T,
    compute_analytic_zt,
    compute_joint_distribution,
    compute_tail_mass,
    joint_vector,
)
from beidan.match_analysis.optimizer import (
    build_residual_weights,
    extract_market_constraints,
    settle_line,
    solve_least_squares,
)

__all__ = [
    "MatchAnalysisAgent",
    "devig_proportional",
    "compute_joint_distribution",
    "compute_analytic_zt",
    "compute_tail_mass",
    "joint_vector",
    "MAX_T",
    "build_residual_weights",
    "settle_line",
    "extract_market_constraints",
    "solve_least_squares",
]
