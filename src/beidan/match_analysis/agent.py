"""Match Analysis Agent implementation.

Ingests standardized CleansedMatchMarket objects, solves for 4-parameter joint
score distribution via least-squares TRF, verifies normalization and tail mass,
and outputs immutable MatchProbabilityAnalysis objects with zero betting recommendations.
"""

from __future__ import annotations

import numpy as np

from beidan.common.types import (
    CleansedMatchMarket,
    ExpectedGoals,
    MatchProbabilityAnalysis,
    ModelParameters,
    SolverDiagnostics,
)
from beidan.match_analysis.model import (
    MAX_T,
    TRIL_AA,
    TRIL_DD,
    TRIL_HH,
    TRIL_TT,
    compute_joint_distribution,
    compute_tail_mass,
    joint_vector,
)
from beidan.match_analysis.optimizer import (
    extract_market_constraints,
    solve_least_squares,
)


class MatchAnalysisAgent:
    """Agent responsible for fitting joint score models and computing objective probabilities."""

    def __init__(
        self,
        max_t: int = MAX_T,
        family: str = "nb_draw_tilt",
        ou_weighting: str = "liquidity",
        ou_weight_mult: float = 1.0,
        btts_weight_mult: float = 1.0,
        devig_method: str = "shin",
    ) -> None:
        if ou_weighting not in ("equal", "liquidity"):
            raise ValueError(f"Unsupported ou_weighting: {ou_weighting!r}")
        if ou_weight_mult <= 0.0 or btts_weight_mult <= 0.0:
            raise ValueError("Weight multipliers must be strictly positive")
        if devig_method not in ("proportional", "power", "shin"):
            raise ValueError(f"Unsupported devig_method: {devig_method!r}")
        self.max_t = max_t
        self.family = family
        self.ou_weighting = ou_weighting
        self.ou_weight_mult = ou_weight_mult
        self.btts_weight_mult = btts_weight_mult
        self.devig_method = devig_method

    def analyze(
        self,
        cleansed: CleansedMatchMarket,
    ) -> MatchProbabilityAnalysis:
        """Fit joint score model and produce objective probability analysis.

        Parameters
        ----------
        cleansed : CleansedMatchMarket
            Standardized cleansed match market data.

        Returns
        -------
        MatchProbabilityAnalysis
            Objective probability analysis containing model parameters,
            convergence diagnostics, expected goals, 11x11 score matrix,
            and derived statistics.
        """
        if not isinstance(cleansed, CleansedMatchMarket):
            raise TypeError(
                f"Expected CleansedMatchMarket input, got {type(cleansed).__name__}"
            )

        # 1. Extract market constraints and fair de-juiced odds
        constraints, group_counts, euq = extract_market_constraints(
            cleansed,
            devig_method=self.devig_method,
        )

        # 2. Solve for optimal model parameters via deterministic multi-start TRF
        best_theta, best_res, start_objectives = solve_least_squares(
            constraints=constraints,
            group_counts=group_counts,
            family=self.family,
            eu_weight_mult=1.0,
            ou_weighting=self.ou_weighting,
            ou_weight_mult=self.ou_weight_mult,
            btts_weight_mult=self.btts_weight_mult,
        )

        p_vec, _ = joint_vector(best_theta, max_t=self.max_t)
        derived_h = float(p_vec[TRIL_DD > 0].sum())
        derived_d = float(p_vec[TRIL_DD == 0].sum())
        derived_a = float(p_vec[TRIL_DD < 0].sum())
        max_euro_dev_pp = 100.0 * max(
            abs(derived_h - euq[0]),
            abs(derived_d - euq[1]),
            abs(derived_a - euq[2]),
        )

        # Enforce hard benchmark constraint (max deviation <= 1.0 pp) if initial fit on noisy/synthetic data exceeds 1.0 pp
        if max_euro_dev_pp > 1.0:
            for mult in (1.5, 2.0, 3.0):
                refit_theta, refit_res, refit_objs = solve_least_squares(
                    constraints=constraints,
                    group_counts=group_counts,
                    family=self.family,
                    eu_weight_mult=mult,
                    ou_weighting=self.ou_weighting,
                    ou_weight_mult=self.ou_weight_mult,
                    btts_weight_mult=self.btts_weight_mult,
                )
                p_vec_refit, _ = joint_vector(refit_theta, max_t=self.max_t)
                h_r = float(p_vec_refit[TRIL_DD > 0].sum())
                d_r = float(p_vec_refit[TRIL_DD == 0].sum())
                a_r = float(p_vec_refit[TRIL_DD < 0].sum())
                dev_refit = 100.0 * max(
                    abs(h_r - euq[0]),
                    abs(d_r - euq[1]),
                    abs(a_r - euq[2]),
                )
                if dev_refit <= 1.0 or dev_refit < max_euro_dev_pp:
                    best_theta = refit_theta
                    best_res = refit_res
                    start_objectives = refit_objs
                    p_vec = p_vec_refit
                    derived_h = h_r
                    derived_d = d_r
                    derived_a = a_r
                    max_euro_dev_pp = dev_refit
                if dev_refit <= 1.0:
                    break

        mu, s, phi, delta = (
            float(best_theta[0]),
            float(best_theta[1]),
            float(best_theta[2]),
            float(best_theta[3]),
        )

        # 3. Generate probability distributions
        p_matrix, total_pmf = compute_joint_distribution(
            mu=mu, s=s, phi=phi, delta=delta, max_t=self.max_t
        )

        # 4. Compute solver diagnostics
        tail_mass = compute_tail_mass(mu=mu, phi=phi, max_t=self.max_t)
        norm_error = abs(float(np.sum(p_vec)) - 1.0)


        diagnostics = SolverDiagnostics(
            success=bool(best_res.success),
            weighted_dist=float(np.dot(best_res.fun, best_res.fun)),
            tail_mass=tail_mass,
            norm_error=norm_error,
            max_euro_dev_pp=max_euro_dev_pp,
            all_start_objectives=tuple(start_objectives),
        )

        # 5. Expected goals (exact vector dot products)
        expected_goals = ExpectedGoals(
            home=float(p_vec @ TRIL_HH),
            away=float(p_vec @ TRIL_AA),
            total=float(p_vec @ TRIL_TT),
            diff=float(p_vec @ TRIL_DD),
        )

        # 6. Derived statistics
        derived_1x2 = {
            "H": derived_h,
            "D": derived_d,
            "A": derived_a,
        }

        derived_total_goals = {
            k: float(p_vec[TRIL_TT == k].sum()) for k in range(7)
        }
        derived_total_goals[7] = float(p_vec[TRIL_TT >= 7].sum())

        derived_btts = {
            "yes": float(p_vec[(TRIL_HH > 0) & (TRIL_AA > 0)].sum()),
            "no": float(p_vec[(TRIL_HH == 0) | (TRIL_AA == 0)].sum()),
        }

        score_matrix_11x11 = p_matrix[:11, :11].tolist()

        full_joint_dist = {
            (int(TRIL_HH[i]), int(TRIL_AA[i])): float(p_vec[i])
            for i in range(len(p_vec))
        }

        match_name = (
            f"{cleansed.home_zh}—{cleansed.away_zh}"
            if (cleansed.home_zh and cleansed.away_zh)
            else f"{cleansed.home_team} vs {cleansed.away_team}"
        )

        return MatchProbabilityAnalysis(
            event_id=cleansed.event_id,
            match_name=match_name,
            kickoff_time=cleansed.kickoff_time,
            model_params=ModelParameters(mu=mu, s=s, phi=phi, delta=delta),
            diagnostics=diagnostics,
            expected_goals=expected_goals,
            score_matrix_11x11=score_matrix_11x11,
            derived_1x2=derived_1x2,
            derived_total_goals=derived_total_goals,
            derived_btts=derived_btts,
            full_joint_distribution=full_joint_dist,
        )
