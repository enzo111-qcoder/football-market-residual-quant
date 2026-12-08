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

### Structural Anti-Blowout Score $S$

$$S = s_{\text{total}} + s_{\text{league}} + s_{\text{intl}} + s_{\text{sot}} + s_{\text{venue}}$$

- **$s_{\text{total}}$**: `+2.0` if $P(\ge 3\text{ goals}) < 0.50$; `-2.0` if $\ge 0.58$; else `0.0`.
- **$s_{\text{league}}$**: `+1.5` for `SP1` / `I1`; `-1.5` for `D1`; `0.0` for `E0` / `F1` / `OTHER`.
- **$s_{\text{intl}}$**: `+1.5` if post-international-break and $0.50 \le p_{\text{fav}} < 0.65$; else `0.0`.
- **$s_{\text{sot}}$**: `+1.0` if recent 5-match Shots-on-Target diff (Fav minus Underdog) $\le -1.0/\text{game}$; `-0.5` if $\ge +1.5/\text{game}$.
- **$s_{\text{venue}}$**: Within $0.50 \le p_{\text{fav}} < 0.65$, `+0.5` for home favorite and `-0.5` for away favorite (accounting for elite away favorites' higher blowout propensity).

### Composite Tie-Breaker Index

$$\text{TieBreakerIndex} = P_{\text{model}}(\text{Anti-Blowout}) + 0.015 \cdot S$$

Each structural point shifts ranking priority by `1.5pp`, breaking ties cleanly inside narrow `3–5pp` probability bands without ever overriding large genuine skill gaps.

### Fat-Tail Pruning Rule

Whenever `is_post_intl_break == True` OR (`league == "D1"` and $P(\ge 3\text{ goals}) \ge 0.58$), Total Goals Top-2 and Exact Score Top-2 markets are automatically pruned from actionable summaries.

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

## 5. Explicit Methodological Boundaries & `v1.1` Roadmap

- **Historical CSV Market Depth**: Open-source `football-data.co.uk` archives contain 3 primary markets (`1X2`, `O/U 2.5`, primary `AH`) without `BTTS` or alternate lines. This matches Rules #1–#3 exactly, while full 6-market joint score matrices are calibrated on live snapshots via The Odds API.
- **2026/27 Live Season Data**: Football-Data ceased recording Pinnacle columns mid-2025/26; Era 3 (`26/27`, $n=608$) uses Shin-devigged market-average opening odds (`AvgH/AvgD/AvgA`, `Avg>2.5/Avg<2.5`).
- **Retail Mispricing Capture**: External CSVs do not include retail fixed-odds lottery archives; simulated retail curves represent a conservative uniform-vig lower bound rather than selective mispricing capture.
- **Planned `v1.1` Enhancement (from community feedback)**: Add a dedicated opening-to-closing **Closing Line Value (CLV)** audit script benchmarking sub-slice opening quotes (`PSH/PAHA`) directly against Pinnacle closing prices (`PSCH/PCAHA`) on held-out seasons.
