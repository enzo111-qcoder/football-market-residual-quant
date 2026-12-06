# System Architecture & Verification Specification

## 1. Decoupled Pipeline Design

The framework enforces strict separation of concerns across four immutable stages so that data quality gates, objective probability estimation, structural feature overlays, and optional ticket mapping never contaminate each other.

```text
Raw Pinnacle Quotes (6 Markets)
        │
        ▼
[1] DataPrepAgent (src/beidan/data_prep/)
    • Schema completeness (H2H + AH + O/U + BTTS)
    • Quote freshness & timestamp monotonicity
    • Overround / arbitrage sanity bounds
    • Output: CleansedMatchMarket (immutable) OR QuarantinedMatch
        │
        ▼
[2] MatchAnalysisAgent (src/beidan/match_analysis/)
    • Shin (1993) insider-equilibrium de-vigging (default: devig_method="shin")
    • Liquidity-weighted constraint weighting (default: ou_weighting="liquidity")
    • 4-parameter Bivariate Negative Binomial + Draw-Tilt (nb_draw_tilt)
    • Multi-start TRF least-squares optimization over 11x11 score grid
    • Acceptance invariant: max European 1X2 deviation <= 1.0pp, tail mass audited
    • Output: MatchProbabilityAnalysis (immutable, zero betting bias)
        │
        ├──▶ [3A] Feature Decision Overlay (src/beidan/features/decision_overlay.py)
        │         • Strictly read-only with respect to MatchProbabilityAnalysis
        │         • Confidence-tier routing, Tie-Breaker index & fat-tail pruning
        │
        └──▶ [3B] Optional BettingRecAgent & Backfill Evaluator (src/beidan/betting_rec/)
                  • Market mapping (SPF, JQS, BF, SXDS) & Kelly/EV ticket checks
                  • Post-match LogLoss & Ranked Probability Score (RPS) evaluation
```

---

## 2. Core Mathematical Model (`nb_draw_tilt`)

For each cleansed fixture, `MatchAnalysisAgent` fits 4 parameters $(\mu, s, \phi, \delta)$ defining the joint score probability mass function $P(H=h, A=a)$ on $0 \le h, a \le 10$:

- **Expected Goals & Split**: $\lambda_H = \mu \cdot \sigma(s)$, $\lambda_A = \mu \cdot (1 - \sigma(s))$ controlling total goal intensity and team strength asymmetry.
- **Overdispersion ($\phi$)**: Negative Binomial dispersion capturing fat-tailed goal variance beyond independent Poisson distributions.
- **Draw-Tilt ($\delta$)**: Diagonal scoreline adjustment aligning low-scoring draw mass (`0:0`, `1:1`, `2:2`) to observed sharp `1X2` and Asian Handicap markets.

All downstream distributions—European `1X2`, arbitrary integer handicaps (`-2`, `-1`, `+1`, `+2`, `+3`), Total Goals (`0`–`6`, `7+`), `BTTS`, and Exact Scores—are derived strictly by marginalizing the normalized $11 \times 11$ joint probability matrix, guaranteeing zero internal arbitrage across markets.

---

## 3. Anti-Leakage Feature Engineering (`src/beidan/features/`)

- **`loader.py`**: Downloads and standardizes Football-Data.co.uk historical Top-5 League archives (`E0`, `D1`, `I1`, `SP1`, `F1`) with zero Odds API credit consumption.
- **`engineering.py`**: Computes schedule, league-regime, and rolling Proxy-xG (`HST - AST`) features strictly grouped by calendar date (`groupby("date", sort=True)`), updating team/league state trackers **only after** pre-match features for the entire matchday have been recorded.
- **`residual_model.py`**: Implements analytical-gradient L2-regularized offset multinomial/binary logistic regression (`L-BFGS-B`) and chronological walk-forward ablation evaluation.
- **`decision_overlay.py`**: Deterministic Module-6 ranking and Markdown reporting engine backed by the 1,785-match controlled tie-breaker experiment.

---

## 4. Verification & CI Suite (`190` Automated Tests)

| Test Module | Coverage Scope |
| :--- | :--- |
| `tests/test_data_prep.py` | Schema validation, staleness rejection, shallow/arbitrage quote quarantine |
| `tests/test_match_analysis.py` | Shin/Power/Proportional de-vigging, TRF convergence, calibration deviation bounds (`<= 1.0pp`) |
| `tests/test_betting_rec.py` | Market mapping, ticket synthesis, LogLoss/RPS backfill evaluator |
| `tests/test_feature_decision_overlay.py` | Tier routing, SP1 vs. D1 tie-breaker dominance, post-international-break fat-tail pruning |
| `tests/e2e/test_tier1_feature.py` – `test_tier4_workload.py` | Boundary, pairwise, and full end-to-end historical batch workloads |

CI runs automatically on every push and pull request via [`.github/workflows/ci.yml`](../.github/workflows/ci.yml).
