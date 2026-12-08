# Top-5 European Football Market-Implied Quant Strategy: Pinnacle Shin De-Vigging, Low-Total Anti-Blowout Alpha & 10-Year Backtest (17,676 Matches)

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Tests: 190 Passed](https://img.shields.io/badge/tests-190%20passed-brightgreen.svg)](tests/)
[![Code Style: Ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](ruff.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Backtest: 17,676 Matches](https://img.shields.io/badge/backtest-17%2C676%20matches%20(11%20seasons)-orange.svg)](docs/STRATEGY.md)

A production-tested, market-implied quantitative football modeling and decision-overlay framework for the **Top-5 European Leagues** (Premier League, La Liga, Serie A, Bundesliga, Ligue 1).

Instead of attempting to out-predict efficient Pinnacle closing lines with noisy standalone ML models, this framework treats **Pinnacle Shin-devigged opening odds** as a calibrated probabilistic prior, solves a **4-parameter Bivariate Negative Binomial + Draw-Tilt joint score distribution**, and applies an **empirically validated Feature Decision Overlay** for confidence-tier routing, high-total blowout pruning, and pricing-divergence selection.

---

## Key Empirical Findings (11 Seasons, 17,676 Pre-Match Opening-Line Matches)

Validated strictly on **pre-match opening lines** (`PSH/PSD/PSA`, `P>2.5/P<2.5`, zero closing-line leakage) across three completely separated eras (`16/17–20/21` historical out-of-sample, `21/22–25/26` recent 5 seasons, and `26/27` live forward test):

![11-Season Pre-Match Factor Stability Backtest](docs/assets/factor_backtest_11y.png)

| Strategy Factor (Pre-Match Opening Lines Only) | Era 1: 16/17–20/21 (`n=9,012`) | Era 2: 21/22–25/26 (`n=8,056`) | Era 3: 26/27* Live (`n=608`) | 10-Year Pure Pinnacle (`n=17,068`) |
| :--- | :---: | :---: | :---: | :---: |
| **#1 Super Anchor (`1X2 ≥ 75%` Favorite Win)** | `80.3%` *(n=911)* | `81.3%` *(n=571)* | **`86.7%`** *(n=45)* | **`80.7%`** *(n=1,482)* |
| **#1 Strong Anchor (`1X2 ≥ 68%` Favorite Win)** | `77.2%` *(n=1,633)* | `76.8%` *(n=1,274)* | **`82.4%`** *(n=91)* | **`77.0%`** *(n=2,907)* |
| **#2 SP1/I1 Low-Total Anti-Blowout (`50–65%` + `<50% O2.5`)** | `73.4%` *(n=158)* | `72.6%` *(n=616)* | **`85.7%`** *(n=28)* | **`72.7%`** *(n=774)* |
| **Unfiltered Mid-Favorite Anti-Blowout (`50–65%`)** | `68.4%` *(n=2,675)* | `68.3%` *(n=2,558)* | `70.5%` *(n=183)* | `68.3%` *(n=5,233)* |
| **Danger Zone: High-Total Mid-Fav (`50–65%` + `≥65% O2.5`)** | `69.2%` *(n=78)* | `63.3%` *(n=147)* | **`61.8%`** *(n=34)* | **`65.3%`** *(-7.4pp vs #2)* |

> **Opening vs. Closing Decay Audit (`21/22–25/26`)**: `#1 Strong Anchor (≥68%)` hit rate is **`76.77%`** on pre-match opening lines (`PSH`) vs. **`77.23%`** on closing lines (`PSCH`) — a negligible **`0.46pp`** gap, confirming real-world tradability hours before kickoff.

---

## The 4 Validated Core Strategy Rules

Full mathematical derivations and controlled experiments are documented in [**`docs/STRATEGY.md`**](docs/STRATEGY.md).

1. **Rule #1 — Confidence-Tier Routing (`1X2 ≥ 68%` Strong Anchor)**
   - Use Shin-devigged Pinnacle `1X2` probabilities strictly to segment fixtures into distinct instruments: **`≥ 68%`** for straight win anchors (`77.0%` 10-year hit rate; `80.7%` at `≥ 75%`), **`50%–65%`** for anti-blowout handicap hunting, and **`< 45%`** coin-flips strictly skipped.
   - Reject marginal `65%–67%` favorites when retail books compress straight-win odds into heavy-vig territory, and avoid chasing `-2` deep-handicap blowouts.
2. **Rule #2 — La Liga / Serie A Low-Total Anti-Blowout Filter (`#2` Core)**
   - Target fixtures with **`50% ≤ Fav Prob < 65%`**, **`League ∈ {La Liga, Serie A}`**, and **`P(Over 2.5) < 50%`** on the underdog anti-blowout side (favorite wins by at most 1 goal: `(+1) Home Win + Draw` or `(-1) Draw + Away Win`).
   - Across 10 years of pure Pinnacle opening lines, **Dual `#2` 2-fold parlays (`N=337`) recorded `+2.1%` ROI (`SE ≈ 5.4pp`, `t ≈ 0.39`)** with the shortest maximum losing streak (**`7` losses**), while **`#1 + #2` (`N=746`) recorded `+1.5%` ROI (`SE ≈ 3.3pp`, `t ≈ 0.45`, `8` max losses)**.
   - **Statistical honesty caveat**: With `N=337` (`SE ≈ 5.4pp`), `+2.1%` is **not** statistically distinguishable from zero as standalone Pinnacle-beating alpha (proving a 2% edge at 2 SE requires ~8,000+ bets). The statistically robust asset is the **structural separation** (`+9.0pp` anti-blowout spread on `n=1,785` controlled matches) used as a risk-filtering overlay when shopping softer retail books.
3. **Rule #3 — High-Total Blowout Filter & Regime Pruning (`P(Over 2.5) ≥ 65%`)**
   - Total-goal expectations fail as a standalone Over/Under direction signal, but serve as the **strongest risk filter for handicap selection**: controlling for identical favorite win probabilities (`52%–62%`, `n=1,785`), low-total matches (`<50% O2.5`) outperform high-total matches (`≥58% O2.5`) by **`+9.0pp`** (`73.7%` vs. `64.7%`) in anti-blowout rate.
   - Automatically downgrade Bundesliga (`D1`, highest blowout rate `33.7%` & extreme-score rate `26.9%`) and prune Total Goals / Exact Score markets during **post-international-break rounds** (extreme score rate jumps `+2.7pp`).
4. **Rule #4 — Pricing Divergence Selection & Parlay Hygiene**
   - **Critical bankroll reality**: Blindly betting into high-vig retail books (`~12%` vig/leg) destroys every directional edge (`-17.7%` to `-23.3%` ROI over 10 years). Positive long-term expectancy requires selectively targeting **retail pricing divergences** (where public favorite bias inflates underdog handicap odds near or above fair Pinnacle odds, `EV ≥ 0.94–1.00+`).
   - Strictly eliminate redundant multi-way combinations (e.g., splitting `(-1) Win + (-1) Draw` when straight `1X2 Win` pays higher synthetic odds) and cap stake sizing at **`≤ 2%–3%`** on `3x+` high-odds underdog singles (10-year tail risk: `19` consecutive losses).

![10-Year 2-Fold Parlay Bankroll & Drawdown Stress Test](docs/assets/parlay_stress_test_10y.png)

---

## Falsified Hypotheses (What We Explicitly Rejected)

To prevent overfitting and narrative bias, every candidate feature was tested via strict chronological walk-forward validation (`21/22–23/24` Train → `24/25` Val → `25/26` Blind Test):

- **Modifying Pinnacle `1X2` probabilities with historical team/schedule features**: Rejected. L2-regularized offset residual models degraded blind-test LogLoss (`0.9641–0.9680` vs. pure Pinnacle Shin `0.9637`). Therefore, **`MatchAnalysisAgent` probabilities are strictly immutable**; features operate downstream in the **Decision Overlay (`decision_overlay.py`)**.
- **Fading favorites with fewer rest days (`rest_diff <= -2d`)**: Rejected. Controlled testing (`52%–62%` band) revealed favorites with fewer rest days actually won **`63.6%`** (blowout `35.2%`) due to elite European-competition squad selection bias.
- **50-50 Handicap Double-Chance (`fav_prob < 45%`)**: Rejected. Despite an `80.9%–83.6%` raw anti-blowout hit rate, retail books compress the favored double-chance leg to `~1.42`, yielding synthetic odds of `~1.04` and negative equal-stake parlay multipliers (`0.71x`).

---

## System Architecture

```mermaid
flowchart LR
    A["Raw Pinnacle Snapshot<br/>(6 Markets: H2H, AH, Alt-AH, O/U, Alt-O/U, BTTS)"] --> B["DataPrepAgent<br/>Schema, Freshness & Overround Gates"]
    B -->|Quarantined| Q["Audit Log (Rejected)"]
    B -->|CleansedMatchMarket| C["MatchAnalysisAgent<br/>Shin De-Vig + Liquidity-Weighted<br/>4-Param NB + Draw-Tilt Solver"]
    C -->|"Immutable 11x11 Score Matrix<br/>(Derived 1X2, AH, O/U, BTTS)"| D["Feature Decision Overlay<br/>(beidan.features.decision_overlay)"]
    D --> E["Tier Routing & Tie-Breaker<br/>(#1 Anchors / #2 Anti-Blowout / Pruning)"]
    C --> F["Retail Odds EV Benchmark<br/>& Parlay Hygiene Optimizer"]
```

See [**`docs/ARCHITECTURE.md`**](docs/ARCHITECTURE.md) for full module contracts, solver specifications, and test-suite architecture.

---

## Quick Start & Reproducibility

### 1. Install
```bash
git clone https://github.com/enzo111-qcoder/football-market-residual-quant.git
cd football-market-residual-quant
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Run Verification Suite (190 Unit & E2E Tests + Lint)
```bash
ruff check src tests scripts
pytest tests/ -q
```

### 3. Reproduce the 10-Year External Backtest & Charts (`0` API Credits)
All historical Top-5 League data is automatically fetched from open-source `football-data.co.uk` archives and cached locally under `data/football_data/`:
```bash
# Phase 1: Walk-forward ablation & controlled tie-breaker audit (21/22–25/26)
python3 scripts/run_feature_backtest.py

# External Backtest A+C: 11-season opening-line stability + 10-year 2-fold parlay stress test
python3 scripts/run_external_backtest_ac.py

# Regenerate 300-DPI README figures
python3 scripts/generate_charts.py
```

### 4. Fetch Live Pinnacle Snapshots (Optional)
Requires a [The Odds API](https://the-odds-api.com/) key via `THE_ODDS_API_KEY` environment variable (or macOS Keychain):
```bash
# Dry-run event discovery (0 credits)
THE_ODDS_API_KEY="your_key" python3 scripts/fetch_pinnacle_odds.py \
  --sport soccer_spain_la_liga \
  --from-utc 2026-12-06T12:00:00Z \
  --to-utc 2026-12-06T22:00:00Z \
  --output-dir data/live_batches/sample \
  --dry-run
```

---

## Repository Layout

```text
├── .github/workflows/ci.yml           # Automated pytest + ruff CI pipeline
├── docs/
│   ├── STRATEGY.md                    # Complete quantitative strategy whitepaper
│   ├── ARCHITECTURE.md                # Pipeline design, solver math & contracts
│   └── assets/                        # 300-DPI reproducible backtest visualizations
├── data/
│   ├── historical_batches/            # Minimal JSON test fixtures for CI
│   └── backfill_truth/                # Ground-truth evaluation fixture for CI
├── scripts/
│   ├── fetch_pinnacle_odds.py         # Low-credit Pinnacle 6-market snapshot fetcher
│   ├── run_feature_backtest.py        # Walk-forward residual ablation & feature audit
│   ├── run_external_backtest_ac.py    # 11-season opening-line + 10Y parlay stress test
│   └── generate_charts.py             # Reproducible Matplotlib visualization generator
├── src/beidan/
│   ├── common/types.py                # Immutable inter-agent data contracts
│   ├── data_prep/                     # Validation, freshness & overround quarantine gates
│   ├── match_analysis/                # Shin devigging, 4-param NB+Draw-Tilt TRF solver
│   ├── features/                      # Anti-leakage feature engineering & Decision Overlay
│   └── betting_rec/                   # Optional ticket mapping & backfill evaluation
└── tests/                             # 190 unit, boundary, pairwise & E2E tests
```

---

## Disclaimer

This repository is published strictly for **quantitative research, statistical modeling, and educational backtesting purposes**. Historical backtest performance does not guarantee future results. Sports markets carry substantial variance and risk of capital loss; always apply strict bankroll limits and comply with applicable local regulations.
