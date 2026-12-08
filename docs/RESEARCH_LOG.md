# Research & Decision Log

**Author:** Enzo Dong ([`@enzo111-qcoder`](https://github.com/enzo111-qcoder) · [`@enzodong_0510`](https://x.com/enzodong_0510))

This log documents the chronological evolution of hypotheses, falsifications, data-hygiene discoveries, and peer-review revisions across `football-market-residual-quant`. Every rule retained in the codebase is tied to a reproducible, zero-leakage empirical test.

---

## `v1.0.0` (2026-12-06) — Market-Implied Priors, ML Ablation & 11-Season Opening-Line Backtest
- **Initial Hypothesis**: Can historical schedule, league-structure, and proxy-xG (Shots-on-Target) features beat Shin-devigged Pinnacle `1X2` closing lines via an L2-regularized offset multinomial logistic model?
- **Result (Falsified for Probability Shifting)**: Strict chronological walk-forward testing (`21/22–23/24` Train → `24/25` Val → `25/26` Blind Test, `N=8,058`) showed every residual model degraded blind-test 1X2 LogLoss (`0.9641–0.9680` vs. pure Pinnacle Shin `0.9637`).
- **Architectural Decision**: Lock `MatchAnalysisAgent` probabilities as strictly immutable; move features downstream into a read-only **Decision Overlay** (`decision_overlay.py`).
- **Controlled Discovery**: Holding favorite win probability fixed inside `[52%, 62%]` (`n=1,785`), low total-goal expectation (`P(O2.5) < 50%`) separated anti-blowout rates by **`+9.0pp`** (`73.7%` vs. `64.7%`), and `SP1/I1` vs. `D1` separated by **`+5.9pp`**.
- **Falsified Traps**:
  - Excluded `rest_diff <= -2d` fade (elite European-competition squad selection bias: tired favorites still won `63.6%`).
  - Rejected 50-50 double-chance handicap parlays (`fav_prob < 45%`) due to severe retail payout compression.

---

## `v1.0.1` (2026-12-08, commit `1f53384`) — Community Peer-Review Statistical Tightening
- **Peer Review (`r/algobetting`)**: Commenters (`iGamingTools`, `SandeshPokharel`, `Goalpickr`) rightly challenged the statistical significance of `+2.1%` ROI on `N=337` 2-fold parlays (`SE ≈ 5.4pp`, `t ≈ 0.39`) and requested direct Opening-to-Closing **CLV** validation plus threshold sensitivity checks.
- **Action Taken**:
  - Updated `README.md` and `docs/STRATEGY.md` to report exact SE & `t-stat` caveats on every 10-year parlay portfolio.
  - Verified a 6-point parameter sensitivity sweep around `#2` showing stable `72.1%–73.7%` hit rates rather than a single lucky parameter cliff.

---

## `v1.1.0` (2026-12-08) — Opening-to-Closing CLV Audit, Quarter-Line AH & Upstream Glitch Catch
- **Question**: Do our rules actually beat Pinnacle closing prices, or does real edge only appear when line-shopping multi-book soft quotes?
- **Upstream Data Hygiene Discovery**: Raw `MaxAHA` backtesting initially surfaced a suspicious `+222%` ROI (`p=0.0000`). Row-level inspection uncovered **37 corrupted rows in `Football-Data.co.uk` (`2025-11-28` to `2025-12-01`)** where `MaxAHA` was logged as `22.00` across all five leagues, plus cross-handicap line mismatches. Added deterministic 2-way sanity guards (`odds / Pin_open <= 1.15`, `AH <= 3.50`, `O/U <= 4.00`) in `clv_audit.py`.
- **Empirical Findings (`19/20–25/26`, `N=11,597`, 34,791 outcomes)**:
  - **Pure Pinnacle Open**: Cannot beat Pinnacle close (`CLV -1.43%` to `-2.02%`, matching Pinnacle's vig).
  - **Multi-Book Line Shopping**: Statistically significant positive CLV (`t = +6.3` to `+13.7`) and positive realized ROI across **both `19/20–21/22` and `22/23–25/26`** on `CleanMax AH (EV >= 1.02)`, `CleanMax O/U 2.5 (EV >= 1.00)`, and `MarketMax 1X2 (<2.0, EV >= 1.00)`—while observing sharp post-2022 opportunity tightening (`~159/season` → `~44/season` on AH).
  - **Mystery Uncovered**: `MarketMax 1X2 (Odds >= 5.0)` lost `-5.75%` ROI despite nominal `+1.65%` Shin CLV, driven by `-0.39pp` residual Shin overestimation on `<15%` longshots.

---

## `v1.2.0` (2026-12-09) — 10-Season Filter Pruning & 5-Method De-Vigging Microstructure Study
- **Follow-Up Audit (`SandeshPokharel` question)**: Split both **Bundesliga (`D1`)** and **Post-International-Break** across all 10 seasons (`16/17–20/21` vs. `21/22–25/26`, `N=17,068`):
  - **Bundesliga (`D1`) vs. `SP1+I1` Confirmed**: Held cleanly across both 5-year eras (`-11.3pp` in `16–21`, `-4.8pp` in `21–26`; **`-8.3pp` pooled**, `n=605` vs. `1,587`).
  - **Post-International-Break Falsified & Retired**: Shrank into noise over 10 seasons (`+0.90pp` extreme-score lift on `n=1,568`; mid-fav win sign flipped between eras `-4.8pp` vs. `+1.5pp`). Retired to `0.0` weight in `decision_overlay.py` and aligned `strong_anchor` strictly to `>= 68%` (with explicit `65%–68%` `marginal_favorite` caution band).
- **Solving the `v1.1` Longshot Calibration Mystery (`devig_benchmark.py`, `N=11,597`, 34,791 outcomes)**:
  - Benchmarked 5 canonical de-vigging models (`Proportional`, `Shin`, `Odds Ratio`, `Power`, `Additive / MWPO`) on closing calibration and downstream `MarketMax 1X2` execution.
  - **Result**: **`Power` de-vigging beat `Shin` on 10-bin ECE in both Era A and Era B** (`0.318pp` vs. `0.395pp` pooled, `-19%` vs. Shin and `-51%` vs. Proportional `0.654pp`), collapsing strong-favorite bias from `+0.56pp` to `+0.08pp`, halving `<15%` longshot bias (`-0.39pp` → `-0.20pp`), cutting false-positive `>=5.0` longshot bets by `27%`, flipping unfiltered `All 1X2 EV >= 1.00` ROI from `-1.00%` (`Shin`) to **`+0.52%`** (`Power`), and elevating `Odds < 2.0` line-shopping to **`+2.50% ± 1.18pp` (`t = +2.12`, `p = 0.034`, `N = 4,137`)**.
- **Attribution & Hygiene**: Added `CITATION.cff`, author package metadata, chart attribution footers, and removed legacy fixture analysis directories so the public repository contains zero personal paths.

---

## `v1.3.0` (2026-12-09) — 15-League European Market Efficiency Frontier (`35,916` Matches, `107,748` Outcomes)
- **Research Question**: Do the `v1.1` / `v1.2` discoveries generalize out-of-domain across lower-liquidity secondary European leagues, and how does market liquidity govern mispricing alpha?
- **Dataset Expansion**: Added 10 unseen Tier-2 European leagues (`E1, E2, D2, SP2, I2, F2, N1, P1, B1, T1`; `N=24,319` matches, `72,957` outcomes, `19/20–25/26`, 0 paid API credits), bringing the total opening-to-closing study to **`35,916` matches / `107,748` outcomes** (`225` additional upstream glitches caught and purged in Tier-2).
- **Four Verified Findings (`H1–H4`)**:
  - **H1**: Pinnacle closing overround splits Tier-1 (`2.70%–2.75%`) vs. Tier-2 (`3.10%–3.69%`), with larger opening→closing shifts in Tier-2 (`3.04pp` vs. `2.75pp`).
  - **H2 (Out-of-Domain De-Vig Triple Crown)**: On `72,957` unseen Tier-2 outcomes, `Power Law` won LogLoss (`1.00713`), Brier (`0.60279`), AND 10-bin ECE (`0.417pp` vs. `Shin` `0.481pp` vs. `Proportional` `0.728pp`), exposing much steeper favorite-longshot bias in Tier-2 (`+4.41pp` strong-favorite error under Proportional).
  - **H3 (Cross-Tier Alpha & Steam Decomposition)**:
    - All-15 pooled `Power Max1X2 < 2.0`: **`N = 8,388`**, **`CLV +0.99% (t=+14.81)`**, **`ROI +2.52% ± 0.85pp (t=+2.97, p=0.0029)`**.
    - All-15 pooled `CleanMax AH (EV >= 1.02)`: **`N = 2,179`**, **`CLV +1.86% (t=+10.03)`**, **`ROI +7.05% ± 1.92pp (t=+3.68, p=0.0002)`** (Tier-2 alone: `+8.05%`, `t=+3.53`, `p=0.0004`, holding across both Era A `+7.84%` and Era B `+8.44%`, and surviving tighter `1.10x` / `1.07x` ratio caps).
    - **Mechanism**: Decomposing Tier-2 AH closing line shifts revealed **`68.4%`** (`465` vs. `215`) moved **in our favor (sharp steam)**, earning **`+21.86% ± 3.96pp` (`t = +5.52`, `p < 1e-7`)** vs. `-9.67%` on adverse moves.
  - **H4 (Universal Football Law)**: Controlled `[52%, 62%]` low-total (`<50% O2.5`) vs. high-total (`>=58% O2.5`) anti-blowout separation replicated identically out-of-domain (`+7.02pp` in Tier-1 vs. **`+7.74pp`** across 10 unseen Tier-2 leagues; `+7.46pp` pooled across `4,428` matches).
