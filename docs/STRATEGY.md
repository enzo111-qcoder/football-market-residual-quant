# Quantitative Football Strategy Whitepaper

This document formalizes the mathematical foundation, empirical validation, risk controls, and explicit boundaries of the **Top-5 European Football Market-Implied Quant Strategy**.

---

## 1. Core Philosophy: Market-Implied Priors + Structural Decision Overlay

Global Top-5 European League closing markets (anchored by Pinnacle) represent some of the highest-liquidity, most information-efficient sports pricing environments in the world. Attempts to replace market prices with standalone historical ML models routinely overfit and underperform in strict out-of-sample testing.

Our architecture separates **probability estimation** from **decision execution**:

1. **Probability Layer (`MatchAnalysisAgent`)**: De-vigs sharp Pinnacle quotes via **Shin (1993)** insider-trading equilibrium normalization and fits a **4-parameter Bivariate Negative Binomial + Draw-Tilt** joint score matrix over $0 \le h, a \le 10$ using liquidity-weighted Trust-Region Reflective (TRF) least squares.
2. **Decision Overlay Layer (`beidan.features.decision_overlay`)**: Strictly downstream and read-only with respect to probabilities. Applies four empirically validated structural features to route fixtures into tiers, break ties between similarly priced candidates, and prune fat-tail regimes.

---

## 2. Empirical Proof Across 17,676 Pre-Match Opening-Line Matches

### 2.1 Walk-Forward Residual Ablation (Why We Do NOT Overwrite Pinnacle Probabilities)

Using strict chronological walk-forward validation on Top-5 European Leagues (`21/22–23/24` Train $n=5,404$ $\rightarrow$ `24/25` Validation $n=1,752$ $\rightarrow$ `25/26` Blind Test $n=902$), we fitted L2-regularized offset multinomial logistic models ($\text{logits} = \log p_{\text{Pinnacle}} + XW + b$) across three anti-leakage feature groups:

| Model / Feature Set | Blind Test 1X2 LogLoss | $\Delta$ vs. Pinnacle | Blind Test O/U 2.5 LogLoss | $\Delta$ vs. Pinnacle | Decision |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Pure Pinnacle Shin Baseline** | **`0.9637`** | — | **`0.6774`** | — | **Retained as Base Prior** |
| + G1: Schedule & Fatigue | `0.9680` | `+0.0043` | `0.6785` | `+0.0011` | Rejected for prob shift |
| + G2: League & Market Structure | `0.9641` | `+0.0004` | `0.6826` | `+0.0052` | Rejected for prob shift |
| + G3: Form & Proxy-xG Bubble | `0.9649` | `+0.0012` | `0.6776` | `+0.0002` | Rejected for prob shift |
| + All Combined | `0.9646` | `+0.0009` | `0.6841` | `+0.0067` | Rejected for prob shift |

Even when restricted solely to close/slight-lean matches (`fav_prob < 62%`, blind test $n=705$), baseline 1X2 LogLoss (`1.0378`) outperformed all residual variants (`1.0386–1.0391`).

### 2.2 Controlled Tie-Breaker Discovery (Where Features Create Massive Structural Separation)

Holding Pinnacle favorite win probability **fixed inside the narrow band `[52%, 62%]`** (mean favorite probability locked at `56.2%–57.2%`, $n=1,785$), four structural features separated empirical anti-blowout rates by **`+4.7pp` to `+9.0pp`**:

| Controlled Slice (`fav_prob` in `[52%, 62%]`) | Matches | Mean Pinnacle Fav | Actual Fav Win | Blowout (`>=2`) | One-Goal (`=1`) | **Anti-Blowout (`<=1`)** | Separation |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **All Matches in Band** | 1,785 | `56.6%` | `58.1%` | `31.0%` | `27.1%` | **`69.0%`** | Baseline |
| **Low Total (`P(O2.5) < 50%`)** | 680 | `56.2%` | `55.4%` | `26.3%` | `29.1%` | **`73.7%`** | **`+9.0pp`** vs. High |
| **High Total (`P(O2.5) >= 58%`)** | 445 | `57.0%` | `58.7%` | `35.3%` | `23.4%` | **`64.7%`** | High-risk blowout |
| **La Liga + Serie A (`SP1 + I1`)** | 778 | `56.6%` | `58.2%` | `28.3%` | **`29.9%`** | **`71.7%`** | **`+5.9pp`** vs. D1 |
| **Bundesliga (`D1`)** | 272 | `56.3%` | `57.4%` | `34.2%` | `23.2%` | **`65.8%`** | Highest blowout |
| **Post-International-Break Round** | 79 | `57.2%` | **`51.9%`** | `26.6%` | `25.3%` | **`73.4%`** | Win rate `-5.3pp` |
| **Underdog SoT-Better (Last 5)** | 200 | `55.9%` | `58.0%` | `27.5%` | `30.5%` | **`72.5%`** | **`+4.7pp`** vs. Dominant |
| **Favorite Rested Less (`<= -2d`)** | 162 | `56.2%` | `63.6%` | `35.2%` | `28.4%` | `64.8%` | *Selection bias trap* |

### 2.3 League Structural Regimes (8,058 Matches, 21/22–25/26)

| League | Matches | Blowout (`>=2`) | One-Goal (`=1`) | Anti-Blowout (`<=1`) | Over 2.5 Rate | Extreme Goals (`0` or `>=5`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **La Liga (`SP1`)** | 1,709 | `26.1%` | **`28.5%`** | **`73.9%`** | `46.7%` | `20.4%` |
| **Serie A (`I1`)** | 1,720 | `27.0%` | `26.6%` | **`73.0%`** | `49.0%` | **`18.5%`** |
| **Ligue 1 (`F1`)** | 1,525 | `29.4%` | `23.2%` | `70.6%` | `53.4%` | `22.0%` |
| **Premier League (`E0`)** | 1,730 | `32.4%` | `23.9%` | `67.6%` | `56.8%` | `22.5%` |
| **Bundesliga (`D1`)** | 1,374 | **`33.7%`** | **`20.3%`** | **`66.3%`** | **`60.6%`** | **`26.9%`** |

---

## 3. Formal Scoring & Tie-Breaker Specification

Implemented deterministically in [`src/beidan/features/decision_overlay.py`](../src/beidan/features/decision_overlay.py):

### Structural Anti-Blowout Score $S$ (`v1.2` Calibrated)

$$S = s_{\text{total}} + s_{\text{league}} + s_{\text{sot}} + s_{\text{venue}}$$

- **$s_{\text{total}}$**: `+2.0` if $P(\ge 3\text{ goals}) < 0.50$; `-2.0` if $\ge 0.58$; else `0.0`.
- **$s_{\text{league}}$**: `+1.5` for `SP1` / `I1`; `-1.5` for `D1` (verified across both 5-year eras `16/17–20/21` and `21/22–25/26`, `-8.3pp` pooled spread); `0.0` for `E0` / `F1` / `OTHER`.
- **$s_{\text{sot}}$**: `+1.0` if recent 5-match Shots-on-Target diff (Fav minus Underdog) $\le -1.0/\text{game}$; `-0.5` if $\ge +1.5/\text{game}$.
- **$s_{\text{venue}}$**: Within $0.50 \le p_{\text{fav}} < 0.65$, `+0.5` for home favorite and `-0.5` for away favorite (accounting for elite away favorites' higher blowout propensity).
- **Retired (`v1.2`)**: `is_post_intl_break` was zero-weighted (`0.0`) after a full 10-season audit (`16/17–25/26`, $n=1,568$; `[52%, 62%]` band $n=344$) showed the extreme-score lift shrank to `+0.90pp` and the mid-favorite win dip flipped sign between eras (`-4.8pp` in `16–21` vs. `+1.5pp` in `21–26`).

### Confidence Tiers (`v1.2` Aligned)
- **`strong_anchor`**: $p_{\text{fav}} \ge 0.68$ (`77.0%` 10Y hit rate).
- **`marginal_favorite`**: $0.65 \le p_{\text{fav}} < 0.68$ (explicit transition caution band).
- **`anti_blowout_zone`**: $0.50 \le p_{\text{fav}} < 0.65$.
- **`balanced_chaos`**: $p_{\text{fav}} < 0.50$.

### Composite Tie-Breaker Index

$$\text{TieBreakerIndex} = P_{\text{model}}(\text{Anti-Blowout}) + 0.015 \cdot S$$

Each structural point shifts ranking priority by `1.5pp`, breaking ties cleanly inside narrow `3–5pp` probability bands without ever overriding large genuine skill gaps.

### Fat-Tail Pruning Rule

Whenever `league == "D1"` and $P(\ge 3\text{ goals}) \ge 0.58$, Total Goals Top-2 and Exact Score Top-2 markets are automatically pruned from actionable summaries.

---

## 4. 10-Year Bankroll, Vig & Losing-Streak Risk Management

External Stress Test C (`16/17–25/26`, pure Pinnacle opening lines, 3-day matchday pairing, 1-unit flat stakes):

| 2-Fold Portfolio | Parlays ($N$) | Win Rate | Pinnacle Avg Mult | Pinnacle ROI (`2%` vig/leg) | Approx. SE (`t-stat`) | Blind Retail ROI (`12%` vig/leg) | Selective Module-4 ROI | 10Y Max Losing Streak |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **P1: `#1 + #1` (Dual Anchors)** | 1,396 | `60.1%` | `1.65x` | `-1.1%` | `±2.2pp` (`-0.50`) | `-19.8%` | `-19.8%` | `9` |
| **P2: `#1 + #2` (Anchor + SP1/I1 Anti)** | 746 | `55.8%` | `1.82x` | `+1.5%` | `±3.3pp` (`+0.45`) | `-18.0%` | `-12.4%` | `8` |
| **P3: `#2 + #2` (Dual SP1/I1 Anti)** | 337 | `51.6%` | `1.98x` | `+2.1%` | `±5.4pp` (`+0.39`) | `-17.7%` | **`-6.1%`** | **`7`** |
| **P4: `#2 Underdog Unb + #2 Anti` (3x)** | 674 | `30.4%` | `3.13x` | `-4.9%` | `±5.5pp` (`-0.89`) | `-23.3%` | `-8.8%` | **`19`** |

> **Statistical Significance Caveat (Peer-Review Update)**: None of the positive Pinnacle-baseline 2-fold ROIs (`P2: +1.5% ± 3.3pp`, `P3: +2.1% ± 5.4pp`) reach statistical significance (`|t| < 0.5`; separating a 2% edge from zero at 2 SE requires ~8,000+ independent bets). Accordingly, this framework does **not** claim proven standalone Pinnacle-beating alpha; rather, it establishes reproducible **structural separation** (`+9.0pp` anti-blowout spread in controlled `[52%, 62%]` testing, $n=1,785$) and **tail-risk discipline** (`7L` vs. `19L` max streak) intended for line-shopping against softer retail pricing.

### Operational Risk Rules
1. **No Blind High-Vig Parlaying**: Double-compounded retail vig (`0.88 × 0.88 = 0.774`) overwhelms small structural advantages. Execution in high-vig retail books is strictly conditioned on identifying **retail mispricing divergences** (`EV >= 0.94–1.00+` on underdog handicaps).
2. **Parlay Structure Hygiene**: Never split a multi-way handicap leg whose union equals a single `1X2` outcome at lower synthetic odds (e.g., `(-1) Win + (-1) Draw` vs. direct `1X2 Win`), and avoid equal-stake double-chance legs where the modal branch pays `< 1.00x` after halving (`O_modal / 2 < 1.0`).
3. **Position Sizing**: Cap flat stake size at **`<= 2%–3%`** of bankroll for `3x+` underdog-single parlays (P4) to survive 15–19 consecutive losing streaks without ruin.

---

## 5. `v1.1` Opening-to-Closing CLV Audit, Soft-Book Mispricing & Longshot Calibration

Implemented in [`src/beidan/features/clv_audit.py`](../src/beidan/features/clv_audit.py) and reproducible via `python3 scripts/run_clv_softbook_study.py` across **7 consecutive Top-5 League seasons (`19/20–25/26`, $N = 11,597$ matches, 0 API credits)**.

### 5.1 Upstream Data-Hygiene Guard
Public historical odds feeds contain sporadic scraper glitches and cross-handicap line mismatches that can severely distort naive backtests. Before running our `v1.1` experiments, raw `MaxAHA` backtests produced a spurious `+222%` ROI (`p=0.0000`) caused by **37 corrupted Football-Data.co.uk rows (`2025-11-28` to `2025-12-01`) where `MaxAHA` was logged as `22.00`** across all five leagues.

Accordingly, `clv_audit.py` enforces a deterministic 2-way sanity guard (`odds / Pin_open <= 1.15`, `AH <= 3.50`, `O/U <= 4.00`) and logs every purged quote (`MaxAH: 40`, `B365AH: 2`, `O/U 2.5: 180`).

### 5.2 Pure Pinnacle Opening vs. Multi-Book Line Shopping (`19/20–25/26`)

All decisions are strictly triggered on pre-match **opening** quotes (`EV_open = Book_open * P_Pinnacle_Shin_open >= threshold`), then evaluated against Shin-devigged **Pinnacle closing** probabilities (`CLV = Book_open * P_Pinnacle_Shin_close - 1`) and exact realized flat-stake ROI (including half-win / half-loss / push settlement for quarter-line Asian Handicaps):

| Experiment / Strategy | `N` | Avg Odds | Opening→Closing CLV (`t-stat`) | Favorable Close | Realized ROI ± SE (`t-stat`, `p-val`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Pin_Open`: `#1 Strong Anchor (>=68% 1X2)` | 1,863 | `1.30` | `-2.02%` (`-21.60`) | `29.8%` | `-1.75% ± 1.30pp` (`-1.34`, `0.1799`) |
| `Pin_Open`: `#2 SP1/I1 Low-O2.5 Underdog AH` | 773 | `1.98` | `-1.43%` (`-6.39`) | `40.4%` | `-2.02% ± 3.27pp` (`-0.62`, `0.5371`) |
| `B365AH`: `All AH (EV >= 1.00)` | 240 | `1.95` | `-1.79%` (`-3.78`) | `52.1%` | `+0.19% ± 5.67pp` (`+0.03`, `0.9733`) |
| `CleanMaxAH`: `All AH (EV >= 1.00)` | 4,898 | `1.99` | `+0.19%` (`+1.75`) | `57.7%` | `+0.95% ± 1.28pp` (`+0.74`, `0.4576`) |
| `CleanMaxAH`: `Underdog AH (EV >= 1.00)` | 2,485 | `1.99` | **`+0.37%` (`+2.50`)** | `56.3%` | `+1.90% ± 1.79pp` (`+1.06`, `0.2894`) |
| `CleanMaxAH`: `All AH (EV >= 1.02)` | 651 | `2.01` | **`+2.41%` (`+7.17`)** | **`68.8%`** | **`+4.70% ± 3.54pp`** (`+1.33`, `0.1846`) |
| `CleanMaxAH`: `Underdog AH (EV >= 1.02)` | 276 | `2.02` | **`+3.03%` (`+6.32`)** | **`68.8%`** | **`+7.28% ± 5.29pp`** (`+1.38`, `0.1684`) |
| `CleanMax O/U 2.5`: `EV >= 1.00` | 4,339 | `1.93` | **`+1.30%` (`+13.68`)** | `60.3%` | `+1.17% ± 1.46pp` (`+0.80`, `0.4215`) |
| `CleanMax O/U 2.5`: `EV >= 1.02` | 590 | `2.04` | **`+3.07%` (`+11.13`)** | **`71.2%`** | `+1.74% ± 4.11pp` (`+0.42`, `0.6724`) |
| `MarketMax 1X2`: `Odds [1.0, 2.0), EV >= 1.00` | 3,091 | `1.60` | **`+0.95%` (`+9.27`)** | `58.6%` | **`+2.64% ± 1.39pp`** (`+1.91`, `0.0566`) |
| `MarketMax 1X2`: `Odds [1.0, 2.0), EV >= 1.02` | 408 | `1.66` | **`+3.21%` (`+10.90`)** | **`72.5%`** | **`+4.90% ± 4.01pp`** (`+1.22`, `0.2211`) |
| `MarketMax 1X2`: `Odds [5.0, inf), EV >= 1.00` | 2,052 | `8.84` | `+1.65%` (`+4.47`) | `52.1%` | **`-5.75% ± 5.95pp`** (`-0.97`, `0.3333`) |

### 5.3 Mechanism: Residual Favorite-Longshot Bias & Retail Vig Shading Asymmetry (`N = 34,791` Outcomes)

| Probability Bucket | Outcomes ($N$) | Pinnacle Shin Close | Actual Hit Rate | Calibration Error | `B365` Mean EV | `MarketAvg` Mean EV | `MarketMax` `P(EV >= 1.00)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Strong Fav (`>=68%`)** | 1,866 | `76.18%` | `76.74%` | **`+0.56pp`** | `0.9688` (`3.1%` vig) | `0.9754` (`2.5%` vig) | **`54.0%`** |
| **Mid Fav (`50–68%`)** | 4,159 | `58.01%` | `58.76%` | **`+0.75pp`** | `0.9608` (`3.9%` vig) | `0.9718` (`2.8%` vig) | **`53.7%`** |
| **Balanced (`30–50%`)** | 9,567 | `38.00%` | `38.03%` | `+0.03pp` | `0.9513` (`4.9%` vig) | `0.9590` (`4.1%` vig) | `35.2%` |
| **Underdog (`15–30%`)** | 15,646 | `23.98%` | `23.79%` | `-0.19pp` | `0.9374` (`6.3%` vig) | `0.9388` (`6.1%` vig) | `31.2%` |
| **Longshot (`<15%`)** | 3,553 | `10.55%` | `10.16%` | **`-0.39pp`** | **`0.8669` (`13.3%` vig)** | **`0.8781` (`12.2%` vig)** | `32.6%` |

Because Shin devigging leaves a residual `-0.39pp` overestimation in the `<15%` tail, a `10.0x` longshot suffers `-3.9%` systematic ROI drag—fully explaining why `MarketMax 1X2 (Odds >= 5.0)` records `-5.75%` realized ROI despite nominal `+1.65%` Shin CLV. Execution must therefore cap decimal odds (`< 2.0` on 1X2 or `~2.0` on 2-way AH / O/U lines).

### 5.4 Cross-Era Stability & Market Tightening Audit (`19/20–21/22` vs. `22/23–25/26`)

| Multi-Book Strategy | Era A: `19/20–21/22` (`5,369` matches) | Era B: `22/23–25/26` (`6,228` matches) |
| :--- | :--- | :--- |
| `Max 1X2 (<2.0, EV >= 1.00)` | `N=1,727` \| `CLV +1.17% (t=+8.03)` \| `ROI +1.69% ± 1.87pp` | `N=1,364` \| `CLV +0.67% (t=+4.77)` \| `ROI +3.86% ± 2.07pp` |
| `CleanMax AH (EV >= 1.02)` | `N=476` \| `CLV +2.33% (t=+5.61)` \| `ROI +4.14% ± 4.13pp` | `N=175` \| `CLV +2.61% (t=+4.72)` \| `ROI +6.23% ± 6.87pp` |
| `CleanMax O/U 2.5 (EV >= 1.00)` | `N=2,756` \| `CLV +1.19% (t=+9.84)` \| `ROI +1.27% ± 1.80pp` | `N=1,583` \| `CLV +1.50% (t=+9.73)` \| `ROI +1.01% ± 2.49pp` |

All three markets maintain positive CLV (`t = +4.72` to `+9.84`) and positive realized ROI in both eras. Meanwhile, opportunity frequency on `CleanMax AH (EV >= 1.02)` tightened from `~159/season` in Era A to `~44/season` in Era B—reflecting sharper soft-book feeds post-2022—while per-bet CLV quality (`+2.61%` vs. `+2.33%`) remained intact.

---

## 6. `v1.2` 5-Method De-Vigging Microstructure & Tail-Calibration Study

Implemented in [`src/beidan/match_analysis/devig.py`](../src/beidan/match_analysis/devig.py) and [`src/beidan/features/devig_benchmark.py`](../src/beidan/features/devig_benchmark.py) (reproducible via `python3 scripts/run_devig_benchmark.py`, 0 API credits).

### 6.1 Pinnacle Closing Calibration Benchmark (`19/20–25/26`, $N = 11,597$ Matches, $34,791$ Outcomes)

| De-Vigging Model | LogLoss | Brier | **10-Bin ECE** | `<15%` Err | `15–30%` Err | `30–50%` Err | `50–68%` Err | `>=68%` Err |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`proportional`** (Multiplicative) | `0.96870` | `0.57569` | `0.654pp` | `-0.97pp` | `-0.38pp` | `+0.17pp` | `+1.24pp` | `+1.34pp` |
| **`odds_ratio`** (Cheung Logit) | `0.96858` | `0.57560` | `0.447pp` | `-0.46pp` | `-0.23pp` | `+0.10pp` | `+0.73pp` | `+0.66pp` |
| **`shin`** (Shin 1993) | `0.96854` | `0.57558` | `0.395pp` | `-0.39pp` | `-0.19pp` | `+0.03pp` | `+0.75pp` | `+0.56pp` |
| **`additive`** (Buchdahl MWPO) | **`0.96854`** | **`0.57556`** | `0.330pp` | **`-0.14pp`** | `-0.14pp` | `-0.03pp` | `+0.63pp` | `+0.20pp` |
| **`power`** (Power Law $q_i^k$) | `0.96855` | `0.57557` | **`0.318pp`** | `-0.20pp` | **`-0.10pp`** | **`-0.02pp`** | **`+0.57pp`** | **`+0.08pp`** |

### 6.2 Downstream `MarketMax 1X2` Line-Shopping Impact (`EV_open >= 1.00`)

| De-Vigging Anchor | `All 1X2` (`N`, CLV, ROI) | `Odds < 2.0` (`N`, CLV, ROI, `t`, `p`) | `Odds >= 5.0` (`N`, ROI) | Era A (`19–22`) `CloseECE` / `<2.0` ROI | Era B (`22–26`) `CloseECE` / `<2.0` ROI |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **`proportional`** | `13,889` \| `+2.46%` \| `-1.28%` | `1,153` \| `+1.09%` \| `+7.32% ± 2.37pp` (`+3.08`, `0.0021`) | `4,395` \| `-3.84%` | `0.585pp` / `+6.82%` | `1.011pp` / `+8.43%` |
| **`odds_ratio`** | `12,701` \| `+1.74%` \| `-0.50%` | `2,853` \| `+0.97%` \| `+2.59% ± 1.44pp` (`+1.81`, `0.0710`) | `2,379` \| `-1.47%` | `0.595pp` / `+2.07%` | `0.757pp` / `+3.28%` |
| **`shin`** | `12,630` \| `+1.56%` \| `-1.00%` | `3,091` \| `+0.95%` \| `+2.64% ± 1.39pp` (`+1.91`, `0.0566`) | `2,052` \| `-5.75%` | `0.530pp` / `+1.69%` | `0.691pp` / `+3.86%` |
| **`additive`** | `12,698` \| `+1.50%` \| **`+0.11%`** | `3,917` \| `+1.02%` \| **`+2.46% ± 1.22pp` (`+2.02`, `0.0436`)** | `1,493` \| `-4.03%` | `0.509pp` / `+1.48%` | `0.594pp` / `+3.58%` |
| **`power`** | `12,779` \| `+1.55%` \| **`+0.52%`** | **`4,137` \| `+1.07% (t=+12.15)` \| `+2.50% ± 1.18pp` (`+2.12`, `0.0336`)** | **`1,489` \| `-1.95%`** | **`0.526pp`** / `+1.57%` | **`0.563pp` / `+3.53% (t=+2.09)`** |

- **Takeaway**: `Power Law` achieves the lowest 10-bin calibration error overall and beats `Shin` in both `19/20–21/22` and `22/23–25/26`. Crucially, on symmetric 2-way markets (Asian Handicap and O/U 2.5 priced near `1.95/1.95`), all five models yield virtually identical probabilities; the choice of de-vigging curve matters decisively on **asymmetric 3-way `1X2` pricing**.

---

## 7. `v1.3` Cross-League European Market Efficiency Frontier (`15 Leagues`, `35,916` Matches)

Implemented in [`src/beidan/features/efficiency_frontier.py`](../src/beidan/features/efficiency_frontier.py) and reproducible via `python3 scripts/run_efficiency_frontier.py` (0 API credits; parallel auto-download across 15 European leagues, `19/20–25/26`, $N = 35,916$ matches / $107,748$ outcomes).

### 7.1 H1: 15-League Efficiency Frontier (Sorted by Pinnacle Closing Overround)

| League | Tier | Matches | Pin Close Vig | Open→Close Move (TV) | `Power 1X2 <2.0` Freq / ROI | `CleanMax AH >=1.02` Freq / ROI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`E0`** Premier League | Tier-1 Top-5 | 2,490 | `2.70%` | `2.58pp` | `38.5%` / `+3.62%` | `5.5%` / `-7.41%` |
| **`F1`** Ligue 1 | Tier-1 Top-5 | 2,182 | `2.71%` | `2.89pp` | `32.5%` / `+0.81%` | `4.9%` / `+15.51%` |
| **`SP1`** La Liga | Tier-1 Top-5 | 2,465 | `2.72%` | `2.80pp` | `33.4%` / `+4.22%` | `5.3%` / `+8.12%` |
| **`I1`** Serie A | Tier-1 Top-5 | 2,475 | `2.75%` | `2.78pp` | `38.7%` / `+4.66%` | `5.8%` / `+5.91%` |
| **`D1`** Bundesliga | Tier-1 Top-5 | 1,985 | `2.75%` | `2.70pp` | `34.7%` / `-2.40%` | `6.6%` / `+3.92%` |
| **`E1`** Championship | Tier-2 Div-2 | 3,568 | `3.10%` | `2.46pp` | `15.6%` / `-2.95%` | `3.2%` / `+13.21%` |
| **`D2`** 2. Bundesliga | Tier-2 Div-2 | 1,919 | `3.16%` | `2.78pp` | `11.1%` / `-12.37%` | `5.1%` / `-9.12%` |
| **`I2`** Serie B | Tier-2 Div-2 | 2,349 | `3.17%` | `3.24pp` | `8.4%` / `+6.84%` | `4.6%` / `+11.13%` |
| **`SP2`** La Liga 2 | Tier-2 Div-2 | 2,960 | `3.27%` | `3.42pp` | `14.3%` / `+2.72%` | `11.4%` / `+6.61%` |
| **`T1`** Super Lig | Tier-2 TopDiv | 2,265 | `3.32%` | `3.51pp` | `26.8%` / `+7.08%` | `8.2%` / `+8.60%` |
| **`P1`** Primeira Liga | Tier-2 TopDiv | 1,986 | `3.32%` | `3.10pp` | `26.4%` / `+4.54%` | `4.9%` / `+5.32%` |
| **`N1`** Eredivisie | Tier-2 TopDiv | 1,904 | `3.36%` | `3.03pp` | `25.5%` / `+2.85%` | `5.7%` / `+17.95%` |
| **`E2`** League One | Tier-2 Div-2 | 3,309 | `3.63%` | `2.73pp` | `17.5%` / `+3.90%` | `4.3%` / `+9.51%` |
| **`F2`** Ligue 2 | Tier-2 Div-2 | 2,194 | `3.65%` | `3.09pp` | `11.3%` / `+6.30%` | `7.9%` / `+10.31%` |
| **`B1`** Belgian Pro | Tier-2 TopDiv | 1,865 | `3.69%` | `3.38pp` | `22.5%` / `+1.65%` | `8.7%` / `+6.37%` |

*(Upstream sanity guards additionally purged `225` corrupted rows across Tier-2 leagues, including `43` `MaxAHA` and `92` `MaxUnder25` glitches.)*

### 7.2 H2: Out-of-Domain 5-Method De-Vigging Generalization (`72,957` Unseen Tier-2 Outcomes)

| De-Vigging Model | LogLoss | Brier | **10-Bin ECE** | `<15%` Err | `15–30%` Err | `30–50%` Err | `50–68%` Err | `>=68%` Err |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `proportional` | `1.00758` | `0.60304` | `0.728pp` | `-1.46pp` | `-0.65pp` | `+0.32pp` | `+1.40pp` | `+4.41pp` |
| `odds_ratio` | `1.00727` | `0.60286` | `0.522pp` | `-0.94pp` | `-0.47pp` | `+0.29pp` | `+0.73pp` | `+3.08pp` |
| `shin` | `1.00724` | `0.60285` | `0.481pp` | `-0.88pp` | `-0.43pp` | `+0.26pp` | `+0.64pp` | `+2.98pp` |
| `additive` | `1.00716` | `0.60281` | `0.418pp` | **`-0.55pp`** | `-0.38pp` | **`+0.25pp`** | **`+0.35pp`** | `+2.70pp` |
| **`power` (Triple Winner)** | **`1.00713`** | **`0.60279`** | **`0.417pp`** | `-0.69pp` | **`-0.35pp`** | `+0.26pp` | **`+0.35pp`** | **`+2.35pp`** |

### 7.3 H3: Cross-Tier Alpha, Era Stability & Tier-2 AH Steam-Move Decomposition

- **Pooled All-15 Leagues (`35,916` matches)**:
  - `Power Max1X2 < 2.0 (EV >= 1.00)`: **`N = 8,388`** | **`CLV = +0.99% (t = +14.81)`** | **`ROI = +2.52% ± 0.85pp (t = +2.97, p = 0.0029)`**.
  - `CleanMax AH (EV >= 1.02)`: **`N = 2,179`** | **`CLV = +1.86% (t = +10.03)`** | **`ROI = +7.05% ± 1.92pp (t = +3.68, p = 0.0002)`** (positive in `13` of `15` European leagues).
  - `CleanMax O/U 2.5 (EV >= 1.00)`: `N = 10,855` | `CLV = +1.43% (t = +23.99)` | `ROI = +1.62% ± 0.93pp (t = +1.73, p = 0.0838)`.
- **Tier-2 Cross-Era Persistence (`19/20–21/22` vs. `22/23–25/26`)**:
  - `Power Max1X2 < 2.0`: Era A `+1.62%` (`CLV +1.06%`) → Era B **`+3.68% ± 1.79pp` (`t = +2.05`, `p = 0.0402`)**.
  - `CleanMax AH (EV >= 1.02)`: Era A **`+7.84% ± 2.82pp` (`t = +2.78`, `p = 0.0054`)** → Era B **`+8.44% ± 3.89pp` (`t = +2.17`, `p = 0.0299`)** (and survives tightening the outlier ratio cap from `1.15x` to `1.10x` → `+8.46%, t=+3.63` and `1.07x` → `+7.36%, t=+2.79`).
  - `CleanMax O/U 2.5` caveat: Positive CLV in both eras (`+1.70%` / `+1.18%`), but Era B realized `-1.10% ± 2.07pp` (within variance of CLV).
- **Tier-2 AH Steam-Move Decomposition (`N = 1,528`)**:
  - `Same Line (AHCh == AHh)`: `N = 848` | `CLV = +1.62% (t=+7.32)` | `ROI = +4.96% ± 3.06pp`.
  - **`Moved Favorable (Sharp Steam)`**: **`N = 465` (`68.4%` of moved lines!)** | **`ROI = +21.86% ± 3.96pp (t = +5.52, p < 1e-7)`**.
  - `Moved Against`: `N = 215` (`31.6%`) | `ROI = -9.67% ± 6.34pp`.

### 7.4 H4: Universal Low-Total Anti-Blowout Structural Spread (`[52%, 62%]`)

- **Tier-1 Top-5**: Low (`<50% O2.5`) `73.3%` ($n=900$) vs. High (`>=58% O2.5`) `66.3%` ($n=662$) → **`+7.02pp`**.
- **All Tier-2 (10 Unseen Leagues)**: Low `73.7%` ($n=2,100$) vs. High `65.9%` ($n=766$) → **`+7.74pp`**.
- **All 15 European Leagues Pooled**: **`73.6%` ($n=3,000$) vs. `66.1%` ($n=1,428$) → `+7.46pp`**.

---

## 8. Explicit Methodological Boundaries

- **Historical CSV Market Depth**: Open-source `football-data.co.uk` archives contain 3 primary markets (`1X2`, `O/U 2.5`, primary `AH`) without `BTTS` or alternate lines. This matches Rules #1–#3 and the `v1.1` CLV study exactly, while full 6-market joint score matrices are calibrated on live snapshots via The Odds API.
- **2026/27 Live Season Data**: Football-Data ceased recording Pinnacle columns mid-2025/26; Era 3 (`26/27`, $n=608$) uses Shin-devigged market-average opening odds (`AvgH/AvgD/AvgA`, `Avg>2.5/Avg<2.5`).
- **Execution Friction & Account Limiting**: `MarketMax` represents the theoretical best price across all tracked bookmakers at the opening snapshot. Live capture requires multi-account access, fast execution before soft books copy Pinnacle moves, and awareness of soft-book stake limits.
