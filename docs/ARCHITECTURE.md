# System Architecture & Verification Specification

## 1. Two Distinct Layers: Live Pipeline Stages vs. Offline Empirical Research Library

To keep terminology strictly aligned with the codebase implementation, this repository consists of **two clearly separated layers**:

1. **Live Snapshot Pipeline Stages (`src/beidan/data_prep/`, `src/beidan/match_analysis/`, `src/beidan/betting_rec/`)**: Deterministic, stateless Python stage classes (`DataPrepAgent`, `MatchAnalysisAgent`, `BettingRecAgent` — named as domain-bounded pipeline stages rather than autonomous LLM agents) that communicate via immutable dataclasses (`src/beidan/common/types.py`) when processing live 6-market Pinnacle snapshots (`H2H`, `AH`, `Alt-AH`, `O/U`, `Alt-O/U`, `BTTS`).
2. **Offline Empirical Research & Statistical Inference Library (`src/beidan/features/`)**: Pure deterministic Python functions and study runners (`scripts/run_*.py`) operating on historical open-source `football-data.co.uk` CSV archives across 5 to 15 European leagues, writing machine-readable JSON reports to `reports/` that directly drive `scripts/generate_charts.py`.

```text
Live 6-Market Pinnacle Snapshot (The Odds API)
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
    • Canonical 5-method de-vigging (devig.py: proportional, shin, odds_ratio, power, additive)
    • Liquidity-weighted constraint weighting (default: ou_weighting="liquidity")
    • 4-parameter Bivariate Negative Binomial + Draw-Tilt (nb_draw_tilt)
    • Multi-start TRF least-squares optimization over 11x11 score grid
    • Acceptance invariant: max European 1X2 deviation <= 1.0pp, tail mass audited
    • Output: MatchProbabilityAnalysis (immutable, zero betting bias)
        │
        ├──▶ [3A] Top-5 Feature Decision Overlay (src/beidan/features/decision_overlay.py)
        │         • Strictly read-only with respect to MatchProbabilityAnalysis
        │         • Confidence-tier routing (>=68% strong anchor), Tie-Breaker index & D1 fat-tail pruning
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

## 3. Offline Empirical Research & Inference Modules (`src/beidan/features/`)

| Module | Scope | Core Function |
| :--- | :---: | :--- |
| **`loader.py`** | Top-5 & All-15 Leagues | Parallel downloader and standardizer for `football-data.co.uk` CSV archives (0 Odds API credits). |
| **`engineering.py`** | Top-5 Leagues | Anti-leakage schedule, league-regime, and rolling Proxy-xG (`HST - AST`) features strictly grouped by calendar date (`groupby("date", sort=True)`). |
| **`residual_model.py`** | Top-5 Leagues | Analytical-gradient L2-regularized offset multinomial/binary logistic regression (`L-BFGS-B`) and chronological walk-forward ablation. |
| **`decision_overlay.py`** | Top-5 Leagues | Deterministic Module-6 routing (`>=68%` strong anchor, `65%–68%` marginal caution, `50%–65%` anti-blowout), tie-breaker scoring, and `D1` fat-tail pruning (`is_post_intl_break` retired to `0.0` in `v1.2`). |
| **`clv_audit.py`** | Top-5 & All-15 Leagues | Opening-to-closing CLV audit, exact quarter-line AH settlement, upstream scraper-glitch sanity guards, and strict 1-bet-per-match enforcement. |
| **`devig_benchmark.py`** | Top-5 & All-15 Leagues | 5-method de-vigging calibration (`LogLoss`, `Brier`, 10-bin `ECE`, 5-bucket bias) and non-circular leave-one-out CLV downstream benchmark. |
| **`efficiency_frontier.py`** | 15 European Leagues | H1–H4 cross-league liquidity frontier, out-of-domain Tier-2 de-vigging, cross-tier upper-bound audit, and ex-post closing `AHCh` stratification. |
| **`stats_inference.py`** | All Studies (`v1.4`) | Liang-Zeger one-way cluster-robust SEs (matchday & league-season), deterministic vectorized 2,000-rep block bootstrap, Benjamini-Hochberg FDR, and Bonferroni adjustments. |
| **`peer_review_hardening.py`** | 15 European Leagues (`v1.4`) | Nested chronological de-vigging validation, 9-endpoint confirmatory ledger (`MarketMax` upper bound vs. Bet365/Bwin/William Hill single books), quote-slippage haircut curves, and SHA-256 data manifest generation. |

---

## 4. Verification & Reproducibility Pipeline (`211` Automated Tests)

| Test Module | Coverage Scope |
| :--- | :--- |
| `tests/test_data_prep.py` | Schema validation, staleness rejection, shallow/arbitrage quote quarantine |
| `tests/test_match_analysis.py` | De-vigging, TRF convergence, calibration deviation bounds (`<= 1.0pp`) |
| `tests/test_betting_rec.py` | Market mapping, ticket synthesis, LogLoss/RPS backfill evaluator |
| `tests/test_feature_decision_overlay.py` | Tier routing (`>=68%`), SP1 vs. D1 tie-breaker dominance, D1 high-total pruning, zero-weighted post-intl-break |
| `tests/test_clv_audit.py` | Exact quarter-line AH settlement, `StatSummary` math, upstream `MaxAHA=22.00` glitch guard |
| `tests/test_devig_benchmark.py` | All 5 de-vigging methods, favorite-longshot ordering, 2-way symmetry, extreme longshot floor |
| `tests/test_efficiency_frontier.py` | 15-league tier classification, ex-post AH closing stratification & glitch purging |
| `tests/test_peer_review_hardening.py` | Clustered SE math, deterministic block bootstrap, BH-FDR/Bonferroni, 1-bet/match & non-circular CLV enforcement, JSON-driven chart reproducibility |
| `tests/e2e/test_tier1_feature.py` – `test_tier4_workload.py` | Boundary, pairwise, and full end-to-end historical batch workloads |

CI runs automatically on every push and pull request across Python `3.11` and `3.12` via [`.github/workflows/ci.yml`](../.github/workflows/ci.yml).
