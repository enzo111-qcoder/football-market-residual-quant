# European Football Market-Implied Quant Strategy: 15-League Efficiency Frontier, De-Vigging Microstructure & CLV Audit (35,916 Matches)

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Release: v1.3.0](https://img.shields.io/badge/release-v1.3.0-purple.svg)](https://github.com/enzo111-qcoder/football-market-residual-quant/releases/tag/v1.3.0)
[![Tests: 201 Passed](https://img.shields.io/badge/tests-201%20passed-brightgreen.svg)](tests/)
[![Code Style: Ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](ruff.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Dataset: 35,916 Matches (15 Leagues)](https://img.shields.io/badge/dataset-35%2C916%20matches%20(15%20leagues)-orange.svg)](docs/STRATEGY.md)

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
3. **Rule #3 — High-Total Blowout Filter & Bundesliga Regime Pruning (`P(Over 2.5) ≥ 65%`)**
   - Total-goal expectations fail as a standalone Over/Under direction signal, but serve as the **strongest risk filter for handicap selection**: controlling for identical favorite win probabilities (`52%–62%`, `n=1,785`), low-total matches (`<50% O2.5`) outperform high-total matches (`≥58% O2.5`) by **`+9.0pp`** (`73.7%` vs. `64.7%`) in anti-blowout rate.
   - Automatically downgrade Bundesliga (`D1`) and prune Total Goals / Exact Score markets on high-total `D1` fixtures (`P(O2.5) ≥ 58%`): across all **10 seasons (`16/17–25/26`)** inside `[52%, 62%]`, `D1` anti-blowout trailed `SP1+I1` in **both 5-year eras** (`60.0%` vs. `71.3%` in `16–21`; `66.4%` vs. `71.2%` in `21–26`; **`63.0%` vs. `71.3%` pooled**, `-8.3pp`).
4. **Rule #4 — Pricing Divergence Selection & Parlay Hygiene**
   - **Critical bankroll reality**: Blindly betting into high-vig retail books (`~12%` vig/leg) destroys every directional edge (`-17.7%` to `-23.3%` ROI over 10 years). Positive long-term expectancy requires selectively targeting **retail pricing divergences** (where public favorite bias inflates underdog handicap odds near or above fair Pinnacle odds, `EV ≥ 0.94–1.00+`).
   - Strictly eliminate redundant multi-way combinations (e.g., splitting `(-1) Win + (-1) Draw` when straight `1X2 Win` pays higher synthetic odds) and cap stake sizing at **`≤ 2%–3%`** on `3x+` high-odds underdog singles (10-year tail risk: `19` consecutive losses).

![10-Year 2-Fold Parlay Bankroll & Drawdown Stress Test](docs/assets/parlay_stress_test_10y.png)

---

## `v1.1` Opening-to-Closing CLV Audit & Soft-Book Mispricing Study (`19/20–25/26`, `N = 11,597`)

Directly answering peer-review questions on **Closing Line Value (CLV)** (`r/algobetting`), `v1.1` benchmarks strictly pre-match opening quotes against **Shin-devigged Pinnacle closing prices** across `11,597` Top-5 League matches (`19/20–25/26`), using exact quarter-line Asian Handicap settlement (`beidan/features/clv_audit.py`).

![v1.1 Opening-to-Closing CLV Audit & Soft-Book Mispricing](docs/assets/clv_softbook_audit_7y.png)

| Execution Venue & Rule (Opening-Line Trigger, 0 Leakage) | `N` | Avg Odds | Opening→Closing CLV (`t-stat`) | Favorable Close | Realized ROI ± SE (`t`, `p`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Pure Pinnacle Open**: `#1 Strong Anchor (≥68% 1X2)` | 1,863 | `1.30` | **`-2.02%`** (`-21.60`) | `29.8%` | `-1.75% ± 1.30pp` (`-1.34`, `0.1799`) |
| **Pure Pinnacle Open**: `#2 SP1/I1 Low-O2.5 Underdog AH` | 773 | `1.98` | **`-1.43%`** (`-6.39`) | `40.4%` | `-2.02% ± 3.27pp` (`-0.62`, `0.5371`) |
| **Multi-Book Line Shop**: `MarketMax 1X2 (<2.0, EV ≥ 1.00)` | 3,091 | `1.60` | **`+0.95%` (`+9.27`)** | `58.6%` | **`+2.64% ± 1.39pp`** (`+1.91`, `0.0566`) |
| **Multi-Book Line Shop**: `CleanMax O/U 2.5 (EV ≥ 1.00)` | 4,339 | `1.93` | **`+1.30%` (`+13.68`)** | `60.3%` | `+1.17% ± 1.46pp` (`+0.80`, `0.4215`) |
| **Multi-Book Line Shop**: `CleanMax AH All (EV ≥ 1.02)` | 651 | `2.01` | **`+2.41%` (`+7.17`)** | **`68.8%`** | **`+4.70% ± 3.54pp`** (`+1.33`, `0.1846`) |
| **Multi-Book Line Shop**: `CleanMax AH Underdog (EV ≥ 1.02)` | 276 | `2.02` | **`+3.03%` (`+6.32`)** | **`68.8%`** | **`+7.28% ± 5.29pp`** (`+1.38`, `0.1684`) |
| **Longshot Tail Trap**: `MarketMax 1X2 (≥5.0, EV ≥ 1.00)` | 2,052 | `8.84` | `+1.65%` (`+4.47`) | `52.1%` | **`-5.75% ± 5.95pp`** (`-0.97`, `0.3333`) |

Key `v1.1` takeaways (full breakdown & Era A vs. Era B stability tables in [`docs/STRATEGY.md`](docs/STRATEGY.md#5-v11-opening-to-closing-clv-audit-soft-book-mispricing--longshot-calibration)):
- **Honest Pinnacle Efficiency Audit**: Betting directly into Pinnacle's own opening quotes yields negative CLV (`-1.43%` to `-2.02%`) almost exactly equal to Pinnacle's vig—confirming our rules cannot beat Pinnacle's closing line on Pinnacle's own prices.
- **Where Statistically Proven Positive CLV Lives (`t = +6` to `+14`)**: Using Shin-devigged Pinnacle opening priors to line-shop multi-book soft quotes produces monotonic positive CLV and positive realized ROI across **both Era A (`19/20–21/22`) and Era B (`22/23–25/26`)** in `1X2 (<2.0)`, quarter-line `AH (EV ≥ 1.02)`, and `O/U 2.5 (EV ≥ 1.00)`.
- **Why Longshots (`≥5.0`) Lose Despite Positive Shin CLV**: Auditing `34,791` Pinnacle closing outcomes reveals residual favorite-longshot bias—actual hit rates beat Shin closing fair probabilities by **`+0.56pp` to `+0.75pp`** on favorites (`≥50%`) but trail by **`-0.39pp`** on `<15%` longshots (`~10x` odds → `-3.9%` systematic ROI drag), compounded by `12.2%–13.3%` retail vig shading on longshots.
- **Upstream Data Hygiene Audit**: Built-in sanity guards (`odds / Pin_open ≤ 1.15`) caught and purged **37 corrupted `25/26` Football-Data.co.uk rows** (`2025-11-28` to `2025-12-01`) where `MaxAHA` was erroneously logged as `22.00` (which otherwise inflated naive AH ROI to a spurious `+222%`).

---

## `v1.2` 5-Method De-Vigging Microstructure Study (`19/20–25/26`, `N = 34,791` Outcomes)

Following up on the `v1.1` longshot calibration trap, `v1.2` benchmarks five canonical de-vigging models (`Proportional`, `Odds Ratio / Logit`, `Shin 1993`, `Additive / MWPO`, and `Power Law`) on Pinnacle closing calibration and downstream multi-book `MarketMax 1X2` line-shopping (`beidan/features/devig_benchmark.py`):

![v1.2 5-Method De-Vigging Microstructure Benchmark](docs/assets/devig_benchmark_7y.png)

| De-Vigging Model (`19/20–25/26`) | Closing LogLoss | Closing Brier | **10-Bin ECE** | Longshot `<15%` Err | Strong Fav `≥68%` Err | `All 1X2` ROI (`EV≥1.00`) | `Odds < 2.0` (`EV≥1.00`) CLV & ROI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Proportional` (Naive)** | `0.96870` | `0.57569` | `0.654pp` | `-0.97pp` | `+1.34pp` | `-1.28%` *(n=13,889)* | `CLV +1.09%` \| `+7.32% ± 2.37pp` *(n=1,153)* |
| **`Odds Ratio` (Cheung Logit)** | `0.96858` | `0.57560` | `0.447pp` | `-0.46pp` | `+0.66pp` | `-0.50%` *(n=12,701)* | `CLV +0.97%` \| `+2.59% ± 1.44pp` *(n=2,853)* |
| **`Shin` (1993 Baseline)** | `0.96854` | `0.57558` | `0.395pp` | `-0.39pp` | `+0.56pp` | `-1.00%` *(n=12,630)* | `CLV +0.95%` \| `+2.64% ± 1.39pp` *(n=3,091)* |
| **`Additive` (Buchdahl MWPO)** | **`0.96854`** | **`0.57556`** | `0.330pp` | **`-0.14pp`** | `+0.20pp` | `+0.11%` *(n=12,698)* | `CLV +1.02%` \| **`+2.46% ± 1.22pp`** *(t=+2.02)* |
| **`Power Law` ($q_i^k$, Best ECE)** | `0.96855` | `0.57557` | **`0.318pp`** | `-0.20pp` | **`+0.08pp`** | **`+0.52%`** *(n=12,779)* | **`CLV +1.07% (t=+12.15)` \| `+2.50% ± 1.18pp` (`t=+2.12, p=0.034`)** |

Key `v1.2` findings (full tables & Era A vs. Era B split in [`docs/STRATEGY.md`](docs/STRATEGY.md#6-v12-5-method-de-vigging-microstructure--tail-calibration-study)):
- **Power Law beats Shin on calibration in both eras**: Cuts 10-bin ECE by **`-19%` vs. Shin** (`0.318pp` vs. `0.395pp`) and **`-51%` vs. Proportional** (`0.654pp`), collapsing strong-favorite bias from `+0.56pp` to **`+0.08pp`** and halving `<15%` longshot bias (`-0.39pp` → `-0.20pp`).
- **Immediate downstream alpha recovery**: Simply switching the opening-line de-vigging anchor from `Shin` to `Power Law` cuts false-positive `≥5.0` longshot bets by **`27%`** (`2,052 → 1,489`), flips unfiltered `All 1X2 EV ≥ 1.00` ROI from `-1.00%` to **`+0.52%`**, and lifts `Odds < 2.0` line-shopping to **`+2.50% ± 1.18pp` (`t = +2.12`, `p = 0.034`, `N = 4,137`)** with positive CLV and ROI in both `19/20–21/22` and `22/23–25/26`.
- **2-Way vs. 3-Way Symmetry**: On symmetric 2-way markets (Asian Handicap & O/U 2.5 around `~1.95/1.95`), all 5 de-vigging models converge to identical `50/50` fair probabilities; model choice is decisive specifically on **asymmetric 3-way `1X2` markets**.

---

## `v1.3` Cross-League European Market Efficiency Frontier (`15 Leagues`, `35,916` Matches, `107,748` Outcomes)

Expanding beyond the Top-5 Leagues (`N = 11,597`) across **10 unseen secondary European leagues** (`E1, E2, D2, SP2, I2, F2, N1, P1, B1, T1`; `N = 24,319`, `72,957` out-of-domain outcomes over `19/20–25/26`, 0 API credits), `v1.3` tests four falsifiable market-microstructure hypotheses (`beidan/features/efficiency_frontier.py`):

![v1.3 15-League European Football Market Efficiency Frontier](docs/assets/efficiency_frontier_15leagues.png)

| European Tier (`19/20–25/26`) | Matches | Pin Close Vig | Open→Close Move (TV) | `Power 1X2 < 2.0` (`EV≥1.00`) | `CleanMax AH` (`EV≥1.02`) | `CleanMax O/U 2.5` (`EV≥1.00`) |
| :--- | :---: | :---: | :---: | :--- | :--- | :--- |
| **Tier-1 Top-5** (`E0,D1,I1,SP1,F1`) | 11,597 | `2.73%` | `2.75pp` | `N=4,137` \| `CLV +1.07%` \| **`+2.50%` (`t=+2.12`)** | `N=651` \| `CLV +2.41%` \| `+4.70%` (`t=+1.33`) | `N=4,339` \| `CLV +1.30%` \| `+1.17%` |
| **Tier-2 Top Div** (`N1,P1,B1,T1`) | 8,020 | `3.42%` | `3.27pp` | `N=2,037` \| `CLV +0.99%` \| **`+4.30%` (`t=+2.67`)** | `N=555` \| `CLV +1.33%` \| **`+9.21%` (`t=+2.37`)** | `N=2,359` \| `CLV +1.55%` \| `+0.10%` |
| **Tier-2 Div 2** (`E1,E2,D2,SP2,I2,F2`) | 16,299 | `3.33%` | `2.92pp` | `N=2,214` \| `CLV +0.86%` \| `+0.92%` (`t=+0.51`) | `N=973` \| `CLV +1.76%` \| **`+7.38%` (`t=+2.62`)** | `N=4,157` \| `CLV +1.49%` \| `+2.94%` (`t=+1.94`) |
| **All Tier-2 Combined (10 Leagues)** | 24,319 | `3.36%` | `3.04pp` | `N=4,251` \| `CLV +0.92%` \| **`+2.54%` (`t=+2.08`)** | `N=1,528` \| `CLV +1.62%` \| **`+8.05%` (`t=+3.53, p=0.0004`)** | `N=6,516` \| `CLV +1.51%` \| `+1.91%` |
| **All 15 Leagues Pooled** | **35,916** | `3.15%` | `2.94pp` | **`N=8,388` \| `CLV +0.99% (t=+14.8)` \| `+2.52% ± 0.85pp` (`t=+2.97, p=0.0029`)** | **`N=2,179` \| `CLV +1.86% (t=+10.0)` \| `+7.05% ± 1.92pp` (`t=+3.68, p=0.0002`)** | `N=10,855` \| `CLV +1.43% (t=+24.0)` \| `+1.62% ± 0.93pp` |

Four core `v1.3` proofs (full per-league frontier & Era A vs. Era B tables in [`docs/STRATEGY.md`](docs/STRATEGY.md#7-v13-cross-league-european-market-efficiency-frontier-15-leagues-35916-matches)):
- **H1 (Liquidity Ladder)**: Pinnacle closing overround cleanly splits Europe into Tier-1 (`2.70%–2.75%`) vs. Tier-2 (`3.10%–3.69%`, `+63 bps` wider), accompanied by steeper opening→closing probability shifts (`3.04pp` vs. `2.75pp`, up to `3.51pp` in `T1` and `3.42pp` in `SP2`).
- **H2 (Out-of-Domain De-Vig Triple Crown on `72,957` Unseen Tier-2 Outcomes)**: `Power Law` wins **all three metrics** completely out-of-domain — LogLoss (`1.00713`), Brier (`0.60279`), and 10-bin ECE (**`0.417pp`** vs. `Shin` `0.481pp` vs. `Proportional` `0.728pp`), while revealing much steeper favorite-longshot bias in Tier-2 (`+4.41pp` strong-favorite error under Proportional).
- **H3 (Tier-2 AH Steam-Move Mechanism)**: Why does Tier-2 `CleanMax AH (EV ≥ 1.02)` earn **`+8.05%` (`t=+3.53`, `p=0.0004`)**—holding in **both Era A (`+7.84%`, `t=+2.78`) and Era B (`+8.44%`, `t=+2.17`)**, and surviving stricter `<= 1.10x` / `<= 1.07x` caps? Decomposing closing handicap shifts (`AHCh != AHh`) proves **`68.4%`** (`465` vs. `215`) of line shifts move **in our favor** (sharp steam already partially priced into Pinnacle opening while soft books lag!), returning **`+21.86% ± 3.96pp` (`t = +5.52`, `p < 1e-7`)** vs. `-9.67%` on adverse moves!
- **H4 (Universal Football Structural Law)**: Inside `[52%, 62%]`, low-total (`<50% O2.5`) vs. high-total (`≥58% O2.5`) anti-blowout separation replicates nearly identically out-of-domain: **`73.3%` vs. `66.3%` (`+7.02pp`) in Tier-1** and **`73.7%` vs. `65.9%` (`+7.74pp`) across 10 unseen Tier-2 leagues** (`+7.46pp` pooled across `4,428` matches).

---

## Falsified Hypotheses (What We Explicitly Rejected or Retired)

To prevent overfitting and narrative bias, every candidate feature was audited across chronological walk-forward tests (`21/22–25/26`) and full 10-season dual-era checks (`16/17–25/26`). Full chronological notes live in [`docs/RESEARCH_LOG.md`](docs/RESEARCH_LOG.md):

- **Modifying Pinnacle `1X2` probabilities with historical team/schedule features**: Rejected. L2-regularized offset residual models degraded blind-test LogLoss (`0.9641–0.9680` vs. pure Pinnacle Shin `0.9637`). Therefore, **`MatchAnalysisAgent` probabilities are strictly immutable**; features operate downstream in the **Decision Overlay (`decision_overlay.py`)**.
- **Post-international-break filter (`is_post_intl_break`)**: **Retired to `0.0` weight in `v1.2.0`**. After peer review prompted a full 10-season split (`16/17–25/26`, `n=1,568` post-break matches; `n=344` in `[52%, 62%]`), the extreme-score lift shrank to `+0.90pp` and the mid-favorite win dip flipped sign between eras (`-4.8pp` in `16–21` vs. `+1.5pp` in `21–26`).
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

### 2. Run Verification Suite (201 Unit & E2E Tests + Lint)
```bash
ruff check src tests scripts
pytest tests/ -q
```

### 3. Reproduce All Studies (`v1.0`–`v1.3`, `35,916` Matches, `0` API Credits)
All historical European League data is automatically fetched in parallel from open-source `football-data.co.uk` archives and cached locally under `data/football_data/`:
```bash
# Phase 1: Walk-forward ablation & controlled tie-breaker audit (21/22–25/26)
python3 scripts/run_feature_backtest.py

# External Backtest A+C: 11-season opening-line stability + 10-year 2-fold parlay stress test
python3 scripts/run_external_backtest_ac.py

# v1.1 Study: 7-season opening-to-closing CLV audit, quarter-line AH & soft-book mispricing
python3 scripts/run_clv_softbook_study.py

# v1.2 Study: 5-method de-vigging calibration & downstream line-shopping benchmark
python3 scripts/run_devig_benchmark.py

# v1.3 Study: 15-league European efficiency frontier (35,916 matches, H1–H4 + AH steam audit)
python3 scripts/run_efficiency_frontier.py

# Regenerate all 300-DPI README figures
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
├── .github/workflows/ci.yml           # Automated pytest + ruff CI pipeline (Py 3.11 & 3.12)
├── CITATION.cff                       # Official academic citation metadata (GitHub Cite)
├── docs/
│   ├── STRATEGY.md                    # Complete quantitative strategy whitepaper
│   ├── ARCHITECTURE.md                # Pipeline design, solver math & contracts
│   ├── RESEARCH_LOG.md                # Chronological hypotheses, falsifications & audits
│   └── assets/                        # 300-DPI reproducible backtest visualizations
├── data/
│   ├── historical_batches/            # Minimal sanitized JSON test fixtures for CI
│   └── backfill_truth/                # Ground-truth evaluation fixture for CI
├── scripts/
│   ├── fetch_pinnacle_odds.py         # Low-credit Pinnacle 6-market snapshot fetcher
│   ├── run_feature_backtest.py        # Walk-forward residual ablation & feature audit
│   ├── run_external_backtest_ac.py    # 11-season opening-line + 10Y parlay stress test
│   ├── run_clv_softbook_study.py      # v1.1 7-season CLV & soft-book mispricing audit
│   ├── run_devig_benchmark.py         # v1.2 5-method de-vigging calibration benchmark
│   ├── run_efficiency_frontier.py     # v1.3 15-league efficiency frontier (35,916 matches)
│   └── generate_charts.py             # Reproducible Matplotlib visualization generator
├── src/beidan/
│   ├── common/types.py                # Immutable inter-agent data contracts
│   ├── data_prep/                     # Validation, freshness & overround quarantine gates
│   ├── match_analysis/                # 5-method devigging, 4-param NB+Draw-Tilt TRF solver
│   ├── features/                      # Decision Overlay, CLV, de-vig & 15-league frontier
│   └── betting_rec/                   # Optional ticket mapping & backfill evaluation
└── tests/                             # 201 unit, boundary, pairwise & E2E tests
```

---

## Author & Citation

**Author:** Enzo Dong — [GitHub (`@enzo111-qcoder`)](https://github.com/enzo111-qcoder) · [X (`@enzodong_0510`)](https://x.com/enzodong_0510)

If you reference this framework, empirical findings, or data-hygiene methodology, please cite via the repository's [`CITATION.cff`](CITATION.cff) (or GitHub's **"Cite this repository"** button):

```bibtex
@software{dong2026football_market_residual_quant,
  author       = {Dong, Enzo},
  title        = {European Football Market-Implied Quant Strategy: 15-League Efficiency Frontier, De-Vigging Microstructure \& CLV Audit},
  version      = {1.3.0},
  year         = {2026},
  month        = dec,
  url          = {https://github.com/enzo111-qcoder/football-market-residual-quant},
  license      = {MIT}
}
```

---

## Disclaimer

This repository is published strictly for **quantitative research, statistical modeling, and educational backtesting purposes**. Historical backtest performance does not guarantee future results. Sports markets carry substantial variance and risk of capital loss; always apply strict bankroll limits and comply with applicable local regulations.
