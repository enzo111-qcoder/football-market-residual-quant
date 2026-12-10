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
- **Dataset Expansion**: Added 10 unseen Tier-2 European leagues (`E1, E2, D2, SP2, I2, F2, N1, P1, B1, T1`; `N=24,319` matches, `72,957` outcomes, `19/20–25/26`, 0 paid API credits), bringing the total opening-to-closing study to **`35,916` matches / `107,748` outcomes** (`228` additional upstream quotes caught and purged in Tier-2, `450` total across all 15 leagues — exported row-by-row in `reports/glitch_exclusion_log.json`).
- **Four Verified Findings (`H1–H4`)** *(updated in `v1.4.0` with strict `1 bet/match` enforcement across all studies)*:
  - **H1**: Pinnacle closing overround splits Tier-1 (`2.70%–2.75%`) vs. Tier-2 (`3.10%–3.69%`), with larger opening→closing shifts in Tier-2 (`3.04pp` vs. `2.75pp`).
  - **H2 (Out-of-Domain De-Vig Triple Crown)**: On `72,957` unseen Tier-2 outcomes, `Power Law` won LogLoss (`1.00713`), Brier (`0.60279`), AND 10-bin ECE (`0.417pp` vs. `Shin` `0.481pp` vs. `Proportional` `0.728pp`), exposing much steeper favorite-longshot bias in Tier-2 (`+4.41pp` strong-favorite error under Proportional).
  - **H3 (Cross-Tier MarketMax Upper Bound & Ex-Post AH Stratification, 1-Bet/Match)**:
    - All-15 pooled `Power Max1X2 < 2.0`: **`N = 8,388`**, **`ROI +2.52% ± 0.85pp` (iid)** (`t_day = +3.01`, `q_FDR = 0.0060` in `v1.4`).
    - All-15 pooled `CleanMax AH (EV >= 1.02)`: **`N = 2,170`**, **`CLV +1.84% (t=+9.93)`**, **`ROI +7.40% ± 1.92pp` (iid)** (Tier-2 alone: `N=1,523`, `+8.34%`, holding across Era A `+8.28%` and Era B `+8.44%`).
    - **Ex-Post Descriptive Stratification (Not an Ex-Ante Filter)**: Stratifying Tier-2 `CleanMax AH` (`N=1,523`) ex-post on realized closing handicap shifts (`AHCh != AHh`) showed **`68.5%`** (`465` vs. `214`) moved favorably (`+21.86% ± 3.96pp`), `844` unchanged (`+5.34% ± 3.07pp`), and `214` adverse (`-9.25% ± 6.35pp`). As noted in peer review, conditioning on realized `AHCh` is descriptive post-treatment stratification and does not establish ex-ante steam predictability.
  - **H4 (Universal Football Structural Separation)**: Controlled `[52%, 62%]` low-total (`<50% O2.5`) vs. high-total (`>=58% O2.5`) anti-blowout separation replicated identically out-of-domain (`+7.02pp` in Tier-1 vs. **`+7.74pp`** across 10 unseen Tier-2 leagues; `+7.46pp` pooled across `4,428` matches).

---

## `v1.4.0` (2026-12-10) — Academic Peer-Review Hardening, Clustered Inference & Full JSON Reproducibility
- **External Academic Peer Review (JQAS / IJF Referee Audit)**: A rigorous methodological audit flagged six core weaknesses in `v1.3.0`: (1) lack of millisecond quote-synchronicity proof in Football-Data `Max*` columns, (2) same-model CLV circularity and in-sample de-vigging selection, (3) unadjusted multiple-hypothesis testing, (4) iid standard errors and multi-side per-match betting, (5) ex-post conditioning in the AH steam-move split, and (6) hardcoded arrays in `scripts/generate_charts.py`.
- **Methodological & Statistical Upgrades Implemented (`stats_inference.py`, `peer_review_hardening.py`)**:
  1. **Strict Nested Chronological De-Vigging Validation**: Selected the winning de-vigging curve strictly on `Era A (19/20–21/22, N=16,663)` → **`power` won (`ECE = 0.396pp` vs. `additive 0.401pp`, `shin 0.437pp`, `proportional 0.557pp`)**, froze `power`, and evaluated blindly on `Era B (22/23–25/26, N=19,253)` → frozen `power` again won (`ECE = 0.530pp` vs. `additive 0.556pp`, `shin 0.627pp`, `proportional 0.915pp`), delivering positive **non-circular cross-model Shin CLV (`+0.27%`, `t=+2.92`)**, while the unweighted leave-one-out 4-model consensus excluding `power` (which includes favorite-biased `proportional`) is `+0.05%` (`t=+0.58`), alongside blind ROI `+3.60%`.
  2. **1-Bet-Per-Match Hygiene Across All Modules**: Enforced `one_bet_per_match=True` (selecting only the single highest `EV_open` side per match) across `clv_audit.py`, `devig_benchmark.py` (which now also uses leave-one-out cross-model closing CLV), `efficiency_frontier.py`, and `peer_review_hardening.py`.
  3. **Clustered SEs, Null-Recentered Block Bootstrap & BH-FDR Multiplicity Ledger**: Evaluated all **9 primary confirmatory endpoints** (`P1–P5` theoretical `MarketMax` upper bound vs. `SB1–SB4` single-bookmaker benchmarks across 3 named bookmakers: Bet365, Bwin, William Hill) under iid, matchday-clustered, and league-season-clustered SEs, 2,000-rep matchday block bootstrap 95% CIs + null-recentered `p_boot` (Phipson-Smyth `(1+count)/(B+1)`), Benjamini-Hochberg FDR (`q_FDR`), and Bonferroni corrections:
     - **All 5 `MarketMax` upper-bound endpoints (`P1–P5`, including blind Era-B holdouts `P1` and `P3`) remain statistically significant** after clustering, null-recentered bootstrap (`p_boot = 0.0005–0.0260`), and BH-FDR (`q_FDR = 0.0017` to `0.0437`; all bootstrap 95% CIs strictly above `0%`).
     - **All 4 single-bookmaker benchmarks (`Bet365 1X2`, `Bet365 AH`, `Bwin 1X2`, `William Hill 1X2`) fail to show any significant positive edge** (`ROI -1.65%` to `+2.21%`, `p_day = 0.43–0.70`, `p_boot = 0.44–0.69`, `q_FDR = 0.65–0.70`), proving why `MarketMax` must be interpreted strictly as a frictionless multi-book upper bound rather than single-account executable alpha.
  4. **Quote-Slippage / Non-Synchronicity Haircut Stress Test**: Penalizing realized odds by `0`, `-50`, `-100`, `-150`, and `-200 bps` shows `Power Max1X2 <2.0` drops below `t_day = 1.96` between `-50 bps` (`+2.01%`, `t_day=+2.41`) and `-100 bps` (`+1.49%`, `t_day=+1.80`), whereas `CleanMax AH (EV >= 1.02)` retains **`+5.60% ± 1.97pp` (`t_day = +2.84`)** even after a `-200 bps` haircut.
  5. **100% JSON-Driven Figures, Verified SHA-256 Manifest & Row-Level Glitch Log**: Committed all machine-readable `reports/*.json`, enforced SHA-256 verification against `reports/data_manifest.json` (`105` CSVs, `combined_sha256 = 9ed0aca8c797...`), exported all `450` excluded glitch quotes row-by-row to `reports/glitch_exclusion_log.json`, rewrote `scripts/generate_charts.py` with **zero hardcoded empirical arrays** (enforced by unit tests), and generated `docs/assets/hardening_audit_v14.png`.
