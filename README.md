# European Football Market-Implied Quant Strategy: 15-League Efficiency Frontier, De-Vigging Microstructure & Peer-Reviewed CLV Audit (35,916 Matches)

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Release: v1.4.0](https://img.shields.io/badge/release-v1.4.0-purple.svg)](https://github.com/enzo111-qcoder/football-market-residual-quant/releases/tag/v1.4.0)
[![Tests: 211 Passed](https://img.shields.io/badge/tests-211%20passed-brightgreen.svg)](tests/)
[![Code Style: Ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](ruff.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Dataset: 35,916 Matches (15 Leagues)](https://img.shields.io/badge/dataset-35%2C916%20matches%20(15%20leagues)-orange.svg)](docs/STRATEGY.md)

An open-source quantitative research and modeling framework investigating **European football betting market microstructure** across **15 European leagues** (`35,916` opening-to-closing matches / `107,748` outcomes over `19/20–25/26`, plus `17,676` Top-5 League matches over 11 seasons).

- **Scope & Architecture Clarity**:
  - **Live Snapshot Pipeline (`src/beidan/data_prep/`, `match_analysis/`, `betting_rec/`)**: Deterministic typed pipeline stage classes (`DataPrepAgent`, `MatchAnalysisAgent`, `BettingRecAgent`) that de-vig sharp Pinnacle quotes, fit a **4-parameter Bivariate Negative Binomial + Draw-Tilt** joint score distribution, and apply a read-only **Top-5 League Decision Overlay (`decision_overlay.py`)**.
  - **Offline Empirical Research Suite (`src/beidan/features/`)**: Pure deterministic Python statistical and backtesting functions across **5 to 15 European leagues** whose machine-readable JSON outputs (`reports/*.json`, backed by an immutable SHA-256 data manifest in `reports/data_manifest.json`) directly generate **every figure** in this repository (`scripts/generate_charts.py`, zero hardcoded arrays).
- **Methodological Honesty First (`v1.4.0`)**: Football-Data.co.uk `Max*` quotes lack millisecond timestamps and bookmaker attribution; therefore all `MarketMax` / `CleanMax` backtests are explicitly framed as a **frictionless theoretical multi-book upper bound** and benchmarked directly against **4 single-bookmaker benchmarks across 3 named bookmakers** (`Bet365` 1X2 & AH, `Bwin` 1X2, `William Hill` 1X2 — none statistically significant) and **quote-slippage haircuts (`0` to `-200 bps`)** under matchday-clustered SEs, 2,000-rep null-recentered block bootstrap, and Benjamini-Hochberg FDR control.

---

## `v1.4` Peer-Review Hardening: Nested Validation, Clustered SEs, BH-FDR & Execution Stress (`N = 35,916`)

Following an independent academic peer review (`v1.4.0`, [`src/beidan/features/peer_review_hardening.py`](src/beidan/features/peer_review_hardening.py) & [`src/beidan/features/stats_inference.py`](src/beidan/features/stats_inference.py)), we rebuilt statistical inference around four institutional safeguards:

1. **Strict Nested Chronological De-Vigging Selection**: Select the winning de-vigging model exclusively on **Era A (`19/20–21/22`, `N = 16,663`)** → **`power` wins** (`ECE = 0.396pp` vs. `additive 0.401pp`, `shin 0.437pp`, `odds_ratio 0.467pp`, `proportional 0.557pp`), freeze `power`, and evaluate blindly on **Era B (`22/23–25/26`, `N = 19,253`)** → frozen `power` again wins (`ECE = 0.530pp` vs. `additive 0.556pp`, `shin 0.627pp`, `proportional 0.915pp`), delivering positive **non-circular cross-model Shin closing CLV (`+0.27%`, `t = +2.92`)** (while the unweighted leave-one-out 4-model consensus excluding `power` — which includes favorite-biased `proportional` — is `+0.05%`, `t = +0.58`).
2. **Strict 1-Bet-Per-Match Hygiene**: Enforced `one_bet_per_match=True` (taking only the single highest-`EV_open` side per fixture) across `clv_audit.py`, `devig_benchmark.py`, `efficiency_frontier.py`, and `peer_review_hardening.py`.
3. **Clustered SEs, 2,000-Rep Null-Recentered Block Bootstrap & BH-FDR Multiplicity Ledger**: Separates **9 confirmatory primary endpoints** (`P1–P5` theoretical `MarketMax` upper bound vs. `SB1–SB4` single-bookmaker benchmarks across 3 named bookmakers) from exploratory subgroup tables, with `p_boot` null-recentered under $H_0: \mu = 0$ and Phipson-Smyth `(1 + count)/(B + 1)` calibration.
4. **Quote-Slippage Haircut Stress Test (`0` to `-200 bps`) & Verified Reproducibility**: Quantifies execution-friction tolerance under matchday-clustered SEs, enforces SHA-256 verification against [`reports/data_manifest.json`](reports/data_manifest.json) (`--verify-manifest`), and exports every excluded quote to row-level [`reports/glitch_exclusion_log.json`](reports/glitch_exclusion_log.json) (`450` quotes across 15 leagues).

![v1.4 Peer-Review Hardening Audit: Clustered SEs, BH-FDR Multiplicity & Slippage Stress](docs/assets/hardening_audit_v14.png)

| ID | Confirmatory Endpoint (1 Bet/Match) | `N` (`Days`/`LgS`) | Non-Circular CLV (`t`) | Realized ROI | `SE` (`iid`/`day`/`lgS`) | Block-Boot 95% CI | `t_day` (`p_day`) | **`q_FDR`** (`p_Bonf`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`P1`** | *Blind Holdout* `EraB Max1X2 <2.0` *(Frozen Power)* | `3,854` (`689`/`60`) | `+0.27%` (`+2.92`) | **`+3.60%`** | `1.23/1.20/1.26pp` | `[+1.38%, +5.91%]` | `+3.01` (`0.0026`) | **`0.0060`** (`0.0237`) |
| **`P2`** | *Upper Bound* `All-15 Max1X2 <2.0` *(Power)* | `8,388` (`1,337`/`105`) | `+0.50%` (`+7.51`) | **`+2.52%`** | `0.85/0.84/0.91pp` | `[+0.89%, +4.12%]` | `+3.01` (`0.0027`) | **`0.0060`** (`0.0239`) |
| **`P3`** | *Blind Holdout* `EraB CleanMax AH >=1.02` | `707` (`361`/`59`) | `+1.97%` (`+6.47`) | **`+7.89%`** | `3.38/3.50/3.34pp` | `[+0.88%, +14.53%]` | `+2.25` (`0.0243`) | **`0.0437`** (`0.2183`) |
| **`P4`** | *Upper Bound* `All-15 CleanMax AH >=1.02` | `2,170` (`832`/`104`) | `+1.84%` (`+9.93`) | **`+7.40%`** | `1.92/2.01/1.88pp` | `[+3.55%, +11.28%]` | `+3.68` (`0.0002`) | **`0.0017`** (`0.0021`) |
| **`P5`** | *Upper Bound* `Tier-2 CleanMax AH >=1.02` | `1,523` (`701`/`69`) | `+1.63%` (`+7.35`) | **`+8.34%`** | `2.28/2.35/2.26pp` | `[+3.61%, +12.80%]` | `+3.55` (`0.0004`) | **`0.0017`** (`0.0035`) |
| **`SB1`** | *Single Book* `Bet365 All-15 1X2 <2.0` | `451` (`316`/`93`) | `-0.91%` (`-3.96`) | `-1.65%` | `3.04/3.05/3.18pp` | `[-7.67%, +4.44%]` | `-0.54` (`0.5875`) | `0.6610` (`1.0000`) |
| **`SB2`** | *Single Book* `Bet365 All-15 AH >=1.00` | `647` (`385`/`97`) | `-1.22%` (`-3.90`) | `+2.21%` | `3.44/3.55/3.90pp` | `[-4.67%, +9.32%]` | `+0.62` (`0.5338`) | `0.6610` (`1.0000`) |
| **`SB3`** | *Single Book* `Bwin All-15 1X2 <2.0` | `1,000` (`533`/`101`) | `-0.08%` (`-0.44`) | `+1.66%` | `2.24/2.12/2.45pp` | `[-2.48%, +5.79%]` | `+0.78` (`0.4330`) | `0.6495` (`1.0000`) |
| **`SB4`** | *Single Book* `William Hill All-15 1X2 <2.0` | `419` (`265`/`65`) | `+0.52%` (`+1.54`) | `+1.47%` | `3.88/3.76/3.87pp` | `[-6.35%, +8.70%]` | `+0.39` (`0.6955`) | `0.6955` (`1.0000`) |

- **Bottom-Line Reality Check**: All five multi-book `MarketMax` upper-bound endpoints (`P1–P5`) remain significant after matchday/league-season clustering, null-recentered block bootstrap (`p_boot = 0.0005` to `0.0260`), and BH-FDR (`q_FDR <= 0.0437`), whereas **zero of the four single-bookmaker benchmarks (`SB1–SB4` across Bet365, Bwin, and William Hill) achieve significance (`q_FDR = 0.65–0.70`)**. Under simulated quote slippage, `Max1X2 <2.0` loses significance beyond `-50 bps` (`+1.49%, t_day=+1.80` at `-100 bps`), while `CleanMax AH >=1.02` retains **`+5.60% ± 1.97pp` (`t_day = +2.84`)** even after a `-200 bps` haircut. Full audit in [`reports/v1_4_hardening_report.json`](reports/v1_4_hardening_report.json) and [`docs/STRATEGY.md`](docs/STRATEGY.md#8-v14-peer-review-hardening-nested-validation-clustered-inference--execution-stress-tests).

---

## `v1.0` Top-5 League Structural Factor Study (`11 Seasons`, `17,676` Matches)

> **Upfront Coverage Disclosure**: `16/17–25/26` (`n=17,068`) uses pure Pinnacle pre-match opening `1X2` odds (`PSH/PSD/PSA`, zero closing-line leakage). Football-Data CSVs for `16/17–18/19` omit Pinnacle O/U 2.5 (`P>2.5/P<2.5`), so O/U 2.5 structural filters span `19/20–26/27` (`8` consecutive seasons). Because Football-Data ceased recording Pinnacle columns mid-25/26, the partial `26/27*` live season (`n=608`) uses market-average opening lines (`AvgH/Avg>2.5`).

![11-Season Pre-Match Factor Stability Backtest](docs/assets/factor_backtest_11y.png)

| Strategy Factor (Top-5 Leagues, Opening Lines) | Era 1: 16/17–20/21 (`n=9,012`) | Era 2: 21/22–25/26 (`n=8,056`) | Era 3: 26/27* Live (`n=608`) | 10-Year Pure Pinnacle (`n=17,068`) |
| :--- | :---: | :---: | :---: | :---: |
| **#1 Super Anchor (`1X2 ≥ 75%` Favorite Win)** | `80.3%` *(n=911)* | `81.3%` *(n=571)* | **`86.7%`** *(n=45)* | **`80.7%`** *(n=1,482)* |
| **#1 Strong Anchor (`1X2 ≥ 68%` Favorite Win)** | `77.2%` *(n=1,633)* | `76.8%` *(n=1,274)* | **`82.4%`** *(n=91)* | **`77.0%`** *(n=2,907)* |
| **#2 SP1/I1 Low-Total Anti-Blowout (`50–65%` + `<50% O2.5`)** | `73.4%` *(n=158)* | `72.6%` *(n=616)* | **`85.7%`** *(n=28)* | **`72.7%`** *(n=774)* |
| **Unfiltered Mid-Favorite Anti-Blowout (`50–65%`)** | `68.4%` *(n=2,675)* | `68.3%` *(n=2,558)* | `70.5%` *(n=183)* | `68.3%` *(n=5,233)* |
| **Danger Zone: High-Total Mid-Fav (`50–65%` + `≥65% O2.5`)** | `69.2%` *(n=78)* | `63.3%` *(n=147)* | **`61.8%`** *(n=34)* | **`65.3%`** *(-7.4pp vs #2)* |

> **Opening vs. Closing Decay Audit (`21/22–25/26`)**: `#1 Strong Anchor (≥68%)` hit rate is **`76.77%`** on pre-match opening lines (`PSH`) vs. **`77.23%`** on closing lines (`PSCH`) — a `0.46pp` gap.

### Top-5 Decision Overlay Rules ([`docs/STRATEGY.md`](docs/STRATEGY.md))
1. **Confidence-Tier Routing (`1X2 ≥ 68%`)**: Segments fixtures into `strong_anchor` (`≥68%`, `77.0%` 10Y hit rate), `marginal_favorite` (`65%–68%` caution band), `anti_blowout_zone` (`50%–65%`), and `balanced_chaos` (`<50%`, skipped).
2. **La Liga / Serie A Low-Total Anti-Blowout (`#2`)**: Targets `50% ≤ Fav Prob < 65%`, `League ∈ {SP1, I1}`, `P(O2.5) < 50%`. On pure Pinnacle opening lines, Dual `#2` 2-fold parlays (`N=337`) recorded `+2.1%` ROI (`SE ≈ 5.4pp`, `t ≈ 0.39` — **not** statistically distinguishable from zero as standalone Pinnacle alpha) with the shortest 10-year max losing streak (`7` losses vs. `19` on 3x high-odds). Its robust contribution is structural risk separation (`+9.0pp` controlled spread on `n=1,785`).
3. **High-Total Blowout Filter & Bundesliga Regime Pruning**: Controlling for identical favorite probabilities (`52%–62%`), low-total matches (`<50% O2.5`) outperform high-total matches (`≥58% O2.5`) by `+9.0pp` (`73.7%` vs. `64.7%`). Bundesliga (`D1`) trailed `SP1+I1` in both 5-year eras (`60.0%` vs. `71.3%` in `16–21`; `66.4%` vs. `71.2%` in `21–26`; `-8.3pp` pooled), triggering automatic high-total fat-tail pruning.
4. **Pricing Divergence & Parlay Hygiene**: Blindly betting into high-vig retail books (`12%` vig/leg) destroys all directional edge (`-17.7%` to `-23.3%` ROI over 10 years).

![10-Year 2-Fold Parlay Bankroll & Drawdown Stress Test](docs/assets/parlay_stress_test_10y.png)

---

## `v1.1` Opening-to-Closing CLV Audit & Soft-Book Mispricing (`19/20–25/26`, `N = 11,597`, 1 Bet/Match)

Benchmarks strictly pre-match opening quotes against Shin-devigged Pinnacle closing prices across `11,597` Top-5 League matches (`beidan/features/clv_audit.py`, exact numbers from [`reports/v1_1_clv_softbook_report.json`](reports/v1_1_clv_softbook_report.json)):

![v1.1 Opening-to-Closing CLV Audit & Soft-Book Mispricing](docs/assets/clv_softbook_audit_7y.png)

| Execution Venue & Rule (1 Bet/Match, Exploratory Top-5 Table) | `N` | Avg Odds | Opening→Closing CLV (`t-stat`) | Favorable Close | Realized ROI ± iid SE (`t`, `p`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Pure Pinnacle Open**: `#1 Strong Anchor (≥68% 1X2)` | 1,863 | `1.30` | **`-2.02%`** (`-21.60`) | `29.8%` | `-1.75% ± 1.30pp` (`-1.34`, `0.1799`) |
| **Pure Pinnacle Open**: `#2 SP1/I1 Low-O2.5 Underdog AH` | 773 | `1.98` | **`-1.43%`** (`-6.39`) | `40.4%` | `-2.02% ± 3.27pp` (`-0.62`, `0.5371`) |
| **MarketMax Upper Bound**: `1X2 (<2.0, EV ≥ 1.00)` | 3,091 | `1.60` | **`+0.95%` (`+9.27`)** | `58.6%` | `+2.64% ± 1.39pp` (`+1.91`, `0.0566`) |
| **CleanMax Upper Bound**: `O/U 2.5 (EV ≥ 1.00)` | 4,254 | `1.93` | **`+1.30%` (`+13.50`)** | `60.2%` | `+1.19% ± 1.47pp` (`+0.81`, `0.4202`) |
| **CleanMax Upper Bound**: `AH All (EV ≥ 1.02)` | 647 | `2.01` | **`+2.31%` (`+6.95`)** | **`68.6%`** | `+5.19% ± 3.55pp` (`+1.46`, `0.1439`) |
| **CleanMax Upper Bound**: `AH Underdog (EV ≥ 1.02)` | 276 | `2.02` | **`+3.03%` (`+6.32`)** | **`68.8%`** | `+7.28% ± 5.29pp` (`+1.38`, `0.1684`) |
| **Longshot Tail Trap**: `MarketMax 1X2 (≥5.0, EV ≥ 1.00)` | 1,853 | `8.87` | `+1.57%` (`+4.06`) | `51.6%` | **`-4.98% ± 6.30pp`** (`-0.79`, `0.4294`) |

- **Pinnacle Efficiency Audit**: Betting directly into Pinnacle's own opening quotes yields negative CLV (`-1.43%` to `-2.02%`), matching Pinnacle's vig—confirming our rules cannot beat Pinnacle's closing line on Pinnacle's own prices.
- **Why Longshots (`≥5.0`) Lose Despite Positive Shin CLV**: Auditing `34,791` Pinnacle closing outcomes reveals residual favorite-longshot bias under Shin (`+0.56pp` to `+0.75pp` on favorites vs. `-0.39pp` on `<15%` longshots, yielding `~-3.9%` drag at `10x` odds), compounded by `12.2%–13.3%` retail vig shading.
- **Upstream Data Hygiene**: Deterministic sanity guards (`odds / Pin_open ≤ 1.15`, `AH ≤ 3.50`, `O/U ≤ 4.00`) caught and purged **37 corrupted `25/26` Football-Data.co.uk rows** (`2025-11-28` to `2025-12-01`) where `MaxAHA` was logged as `22.00`.

---

## `v1.2` 5-Method De-Vigging Microstructure Study (`19/20–25/26`, `N = 34,791` Outcomes)

Benchmarks five canonical de-vigging models (`Proportional`, `Odds Ratio / Logit`, `Shin 1993`, `Additive / MWPO`, `Power Law`) on closing calibration and downstream 1-bet/match `MarketMax 1X2` execution with **non-circular leave-one-out (`LOO`) cross-model closing CLV** ([`reports/v1_2_devig_benchmark_report.json`](reports/v1_2_devig_benchmark_report.json)):

![v1.2 5-Method De-Vigging Microstructure Benchmark](docs/assets/devig_benchmark_7y.png)

| De-Vigging Model (`19/20–25/26`) | Closing LogLoss | Closing Brier | **10-Bin ECE** | Longshot `<15%` Err | Strong Fav `≥68%` Err | `All 1X2` ROI (`1 Bet/Match`) | `Odds < 2.0` LOO CLV & ROI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Proportional` (Naive)** | `0.96870` | `0.57569` | `0.654pp` | `-0.97pp` | `+1.34pp` | `-1.06%` *(n=9,636)* | `LOO +2.18%` \| `+7.32% ± 2.37pp` *(n=1,153)* |
| **`Odds Ratio` (Cheung Logit)** | `0.96858` | `0.57560` | `0.447pp` | `-0.46pp` | `+0.66pp` | `-0.73%` *(n=9,368)* | `LOO +1.01%` \| `+2.59% ± 1.44pp` *(n=2,853)* |
| **`Shin` (1993 Baseline)** | `0.96854` | `0.57558` | `0.395pp` | `-0.39pp` | `+0.56pp` | `-1.18%` *(n=9,338)* | `LOO +0.87%` \| `+2.64% ± 1.39pp` *(n=3,091)* |
| **`Additive` (Buchdahl MWPO)** | **`0.96854`** | **`0.57556`** | `0.330pp` | **`-0.14pp`** | `+0.20pp` | `-0.46%` *(n=9,496)* | `LOO +0.51%` \| `+2.46% ± 1.22pp` *(n=3,917)* |
| **`Power Law` ($q_i^k$, Best ECE)** | `0.96855` | `0.57557` | **`0.318pp`** | `-0.20pp` | **`+0.08pp`** | **`+0.71%`** *(n=9,589)* | **`LOO +0.41% (t=+4.79)` \| `+2.50% ± 1.18pp` *(n=4,137)*** |

- `Power Law` reduces 10-bin ECE by `-19%` vs. `Shin` and `-51%` vs. `Proportional`, cuts false-positive `≥5.0` longshot bets by `24%` (`1,853 → 1,410`), and is the only anchor yielding positive unfiltered `All 1X2` ROI (`+0.71%`). Strict nested chronological validation (fitting on Era A and freezing for Era B) is audited in `v1.4` above.

---

## `v1.3` Cross-League European Market Efficiency Frontier (`15 Leagues`, `35,916` Matches, `107,748` Outcomes)

Expanding beyond the Top-5 Leagues across **10 unseen secondary European leagues** (`E1, E2, D2, SP2, I2, F2, N1, P1, B1, T1`; `N = 24,319`, `72,957` out-of-domain outcomes, `19/20–25/26`, 0 API credits; exact 1-bet/match outputs in [`reports/v1_3_efficiency_frontier_report.json`](reports/v1_3_efficiency_frontier_report.json)):

![v1.3 15-League European Football Market Efficiency Frontier](docs/assets/efficiency_frontier_15leagues.png)

| European Tier (`19/20–25/26`, 1 Bet/Match) | Matches | Pin Close Vig | Open→Close Move (TV) | `Power Max1X2 < 2.0` *(Upper Bound)* | `CleanMax AH >= 1.02` *(Upper Bound)* | `CleanMax O/U 2.5 >= 1.00` |
| :--- | :---: | :---: | :---: | :--- | :--- | :--- |
| **Tier-1 Top-5** (`E0,D1,I1,SP1,F1`) | 11,597 | `2.73%` | `2.75pp` | `N=4,137` \| `+2.50% ± 1.18pp` | `N=647` \| `+5.19% ± 3.55pp` | `N=4,254` \| `+1.19% ± 1.47pp` |
| **Tier-2 Top Div** (`N1,P1,B1,T1`) | 8,020 | `3.42%` | `3.27pp` | `N=2,037` \| `+4.30% ± 1.61pp` | `N=553` \| `+9.61% ± 3.89pp` | `N=2,304` \| `+0.11% ± 2.06pp` |
| **Tier-2 Div 2** (`E1,E2,D2,SP2,I2,F2`) | 16,299 | `3.33%` | `2.92pp` | `N=2,214` \| `+0.92% ± 1.81pp` | `N=970` \| `+7.61% ± 2.82pp` | `N=4,104` \| `+3.08% ± 1.52pp` |
| **All Tier-2 Combined (10 Leagues)** | 24,319 | `3.36%` | `3.04pp` | `N=4,251` \| `+2.54% ± 1.22pp` | **`N=1,523` \| `+8.34% ± 2.35pp` *(day-SE, `q=0.0017`)*** | `N=6,408` \| `+2.01% ± 1.23pp` |
| **All 15 Leagues Pooled** | **35,916** | `3.15%` | `2.94pp` | **`N=8,388` \| `+2.52% ± 0.84pp` *(day-SE, `q=0.0060`)*** | **`N=2,170` \| `+7.40% ± 2.01pp` *(day-SE, `q=0.0017`)*** | `N=10,662` \| `+1.68% ± 0.94pp` |

Four core `v1.3` empirical findings ([`docs/STRATEGY.md`](docs/STRATEGY.md#7-v13-cross-league-european-market-efficiency-frontier-15-leagues-35916-matches)):
- **H1 (Liquidity Ladder)**: Pinnacle closing overround splits Europe into Tier-1 (`2.70%–2.75%`) vs. Tier-2 (`3.10%–3.69%`, `+63 bps` wider), accompanied by steeper opening→closing probability shifts (`3.04pp` vs. `2.75pp`).
- **H2 (Out-of-Domain De-Vigging on `72,957` Unseen Tier-2 Outcomes)**: `Power Law` ranks first on all three calibration metrics out-of-domain — LogLoss (`1.00713`), Brier (`0.60279`), and 10-bin ECE (**`0.417pp`** vs. `Shin` `0.481pp` vs. `Proportional` `0.728pp`).
- **H3 (Cross-Tier Upper Bound & Ex-Post AH Stratification)**: Tier-2 `CleanMax AH (EV ≥ 1.02)` earns **`+8.34%`** across both Era A (`+8.28%`) and Era B (`+8.44%`). Stratifying those `1,523` bets **ex-post on realized closing handicap shifts (`AHCh != AHh`)** is a purely descriptive post-treatment decomposition (not an ex-ante trading filter): `68.5%` (`465` vs. `214`) of moved lines shifted favorably (`+21.86% ± 3.96pp`), `844` remained unchanged (`+5.34% ± 3.07pp`), and `214` moved adversely (`-9.25% ± 6.35pp`).
- **H4 (Out-of-Domain Structural Replication)**: Controlled `[52%, 62%]` low-total (`<50% O2.5`) vs. high-total (`≥58% O2.5`) anti-blowout separation replicates across unseen leagues: **`+7.02pp` in Tier-1** (`73.3%` vs. `66.3%`) and **`+7.74pp` across 10 Tier-2 leagues** (`73.7%` vs. `65.9%`; `+7.46pp` pooled across `4,428` matches).

---

## Falsified Hypotheses (What We Explicitly Rejected or Retired)

Full chronological decisions live in [`docs/RESEARCH_LOG.md`](docs/RESEARCH_LOG.md):

- **Modifying Pinnacle `1X2` probabilities with historical team/schedule features**: Rejected. L2-regularized offset residual models degraded blind-test LogLoss (`0.9641–0.9680` vs. pure Pinnacle Shin `0.9637`). `MatchAnalysisAgent` probabilities remain strictly immutable.
- **Post-international-break filter (`is_post_intl_break`)**: **Retired to `0.0` weight in `v1.2.0`** after a 10-season split (`16/17–25/26`, `n=1,568`) showed the mid-favorite win dip flipped sign across eras (`-4.8pp` vs. `+1.5pp`).
- **Fading favorites with fewer rest days (`rest_diff <= -2d`)**: Rejected due to elite European-competition squad selection bias (`63.6%` win rate inside `[52%, 62%]`).
- **50-50 Handicap Double-Chance (`fav_prob < 45%`)**: Rejected due to severe retail payout compression (`~1.04` synthetic odds).
- **Single-bookmaker retail execution (`Bet365`, `Bwin`, `William Hill`)**: Audited in `v1.4.0` — none achieved statistically significant ROI (`q_FDR = 0.65–0.70`), rejecting passive single-account execution.

---

## System Architecture

```mermaid
flowchart LR
    A["Live 6-Market Snapshot<br/>(H2H, AH, Alt-AH, O/U, Alt-O/U, BTTS)"] --> B["DataPrepAgent<br/>(Typed Pipeline Stage:<br/>Schema & Freshness Gates)"]
    B -->|Quarantined| Q["Audit Log (Rejected)"]
    B -->|CleansedMatchMarket| C["MatchAnalysisAgent<br/>(De-Vig + 4-Param NB<br/>+ Draw-Tilt TRF Solver)"]
    C -->|"Immutable 11x11 Score Matrix"| D["Top-5 Decision Overlay<br/>(beidan.features.decision_overlay)"]
    D --> E["Tier Routing & Pruning<br/>(#1 Anchors / #2 Anti-Blowout)"]
    H["Offline Historical CSVs<br/>(15 Leagues, SHA-256 Manifest)"] --> R["Offline Empirical Modules<br/>(clv_audit, devig_benchmark,<br/>efficiency_frontier, hardening)"]
    R --> J["Machine-Readable Reports<br/>(reports/*.json) -> 6 Charts"]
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

### 2. Run Verification Suite (211 Unit, Statistical & E2E Tests + Lint)
```bash
ruff check src tests scripts
pytest tests/ -q
```

### 3. Reproduce All Studies (`v1.0`–`v1.4`, `35,916` Matches, `0` API Credits)
All historical European League CSV archives are auto-downloaded from `football-data.co.uk`, hashed into `reports/data_manifest.json`, and processed into `reports/*.json`, which directly drive all 6 figures:
```bash
# Phase 1: Walk-forward residual ablation & controlled tie-breaker audit (21/22–25/26)
python3 scripts/run_feature_backtest.py

# External Backtest A+C: 11-season opening-line stability + 10Y 2-fold parlay stress test -> reports/external_backtest_ac_report.json
python3 scripts/run_external_backtest_ac.py

# v1.1 Study: 7-season CLV audit, quarter-line AH & soft-book mispricing -> reports/v1_1_clv_softbook_report.json
python3 scripts/run_clv_softbook_study.py

# v1.2 Study: 5-method de-vigging calibration & non-circular LOO CLV -> reports/v1_2_devig_benchmark_report.json
python3 scripts/run_devig_benchmark.py

# v1.3 Study: 15-league efficiency frontier (35,916 matches, H1–H4) -> reports/v1_3_efficiency_frontier_report.json
python3 scripts/run_efficiency_frontier.py

# v1.4 Study: Nested validation, clustered SEs, BH-FDR ledger, slippage curve, row-level glitch log & SHA-256 manifest verification
python3 scripts/run_peer_review_hardening.py --verify-manifest reports/data_manifest.json

# Regenerate all 6 300-DPI figures strictly from reports/*.json (zero hardcoded empirical arrays)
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
│   ├── STRATEGY.md                    # Complete quantitative strategy & v1.4 hardening whitepaper
│   ├── ARCHITECTURE.md                # Live pipeline vs. offline research library specification
│   ├── RESEARCH_LOG.md                # Chronological hypotheses, falsifications & peer-review audits
│   └── assets/                        # 6 300-DPI charts generated strictly from reports/*.json
├── reports/
│   ├── data_manifest.json             # Immutable SHA-256 manifest of all 105 CSV archives
│   ├── glitch_exclusion_log.json      # Row-level exclusion log of all 450 purged upstream glitches
│   ├── external_backtest_ac_report.json
│   ├── v1_1_clv_softbook_report.json
│   ├── v1_2_devig_benchmark_report.json
│   ├── v1_3_efficiency_frontier_report.json
│   └── v1_4_hardening_report.json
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
│   ├── run_peer_review_hardening.py   # v1.4 nested validation, clustered SEs, BH-FDR & manifest
│   └── generate_charts.py             # 100% JSON-driven Matplotlib visualization generator
├── src/beidan/
│   ├── common/types.py                # Immutable pipeline data contracts
│   ├── data_prep/                     # Validation, freshness & overround quarantine gates
│   ├── match_analysis/                # 5-method devigging, 4-param NB+Draw-Tilt TRF solver
│   ├── features/                      # Overlay, CLV, de-vig, frontier, clustered inference & hardening
│   └── betting_rec/                   # Optional ticket mapping & backfill evaluation
└── tests/                             # 211 unit, statistical, boundary, pairwise & E2E tests
```

---

## Author & Citation

**Author:** Enzo Dong — [GitHub (`@enzo111-qcoder`)](https://github.com/enzo111-qcoder) · [X (`@enzodong_0510`)](https://x.com/enzodong_0510)

If you reference this framework, empirical findings, or data-hygiene methodology, please cite via [`CITATION.cff`](CITATION.cff) (or GitHub's **"Cite this repository"** button):

```bibtex
@software{dong2026football_market_residual_quant,
  author       = {Dong, Enzo},
  title        = {European Football Market-Implied Quant Strategy: 15-League Efficiency Frontier, De-Vigging Microstructure \& Peer-Reviewed CLV Audit},
  version      = {1.4.0},
  year         = {2026},
  month        = dec,
  url          = {https://github.com/enzo111-qcoder/football-market-residual-quant},
  license      = {MIT}
}
```

---

## Disclaimer

This repository is published strictly for **quantitative research, statistical modeling, and educational backtesting purposes**. Historical backtest performance — particularly frictionless `MarketMax` upper bounds — does not guarantee live executable alpha or future results. Sports markets carry substantial variance and risk of capital loss; always apply strict bankroll limits and comply with applicable local regulations.
