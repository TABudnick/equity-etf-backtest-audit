# Multi-Factor Equity & ETF Backtest Audit: Quantifying Bias, Turnover Friction, and Universe Effects

## Executive Summary

Naive cross-sectional equity backtests built on free daily OHLCV data frequently produce inflated Sharpe ratios (>1.5) that fail immediately in live trading. This repository documents a rigorous, end-to-end audit of a systematic market-neutral multi-factor S&P 500 equity strategy—and a subsequent survivorship-free 38-ETF multi-asset extension—built in Python.

**Core Research Result:** An initial walk-forward S&P 500 multi-factor strategy posting a **1.52 net Sharpe ratio and 17.5% annualized alpha** degraded to near-zero economic edge once four institutional backtest controls were enforced:
1. **Exact stock-level turnover and short-borrow accounting** (replacing factor-weight-only fee approximations).
2. **Strictly causal rolling volatility targeting** (eliminating full-sample variance look-ahead).
3. **Point-in-time (PIT) S&P 500 entry masking** (exposing a **-0.98 Sharpe pre-inclusion bias** in Amihud illiquidity).
4. **Strict chronological In-Sample / Out-of-Sample separation** paired with Deflated Sharpe Ratio (DSR) and CAPM alpha $t$-statistics.

Because neither the cleaned S&P 500 equity book nor a survivorship-free 38-ETF CTA + within-group relative-value book cleared the in-sample deployment threshold net of costs, **the strategy was rejected for live deployment**. The repository is preserved as a reusable, leak-free Python backtesting framework and empirical bias-audit benchmark.

---

## Backtest Engine Architecture

All final experiments are executed on a strictly causal, vectorized + exact-drift Python engine (`src/`):
- **Signal Lag & Weight Drift:** All signals are computed at close $t-1$ and trade into day $t$ returns; stock/ETF weights drift daily via $w_t \leftarrow w_t (1 + r_t) / (1 + R_{\text{net}, t})$.
- **Position-Level Friction:** Models two-way asset-level notional turnover ($\sum_i |w_{i,t}^{\text{target}} - w_{i,t^-}|$) at **10 bps** (equities) or **5 bps** (liquid ETFs), plus **30–40 bps** annualized short-borrow costs and time-varying cash collateral interest using 13-week US T-bill yields (`^IRX`).
- **Turnover Suppression:** Implements rank hysteresis buffering (enter top/bottom decile, hold until outside top/bottom quartile) and position-level execution deadbands (`0.5%` NAV).
- **Stabilized Allocation:** Replaces unconstrained Max-Sharpe SLSQP with **Ledoit-Wolf covariance shrinkage**, **Equal Risk Contribution (ERC)** risk parity, and L2/turnover-regularized optimization under explicit gross-leverage caps.

---

## Empirical Audit Findings

### 1. Eliminating Backtest Inflation (S&P 500, 2015–2026)

| Audit Stage | Key Methodological Change | IS Net Sharpe | OOS Net Sharpe | 2-Way Turnover | Diagnostic Takeaway |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Baseline (Flawed)** | Factor-level fees only, full-sample vol scaling, 1-day reversal, unmasked 2026 tickers (`2020–2026`) | 1.52 *(full)* | — | Undercounted | 1-day reversal generated hidden daily stock churn; full-sample std leaked future volatility |
| **Refactored Engine** | Exact stock-level drift & 10 bps TC, 40 bps borrow, causal 60d vol, Ledoit-Wolf SLSQP (`17–23` IS / `24–26` OOS) | **-0.04** | **+1.35** | 30.8x / 17.0x | Fails deployment bar: all 32 IS grid combinations lost money net of costs (`-22.2%` Max DD) |
| **Turnover Control** | Added `0.90 / 0.75` rank hysteresis buffer + `21d` cadence (`2017–2023` IS) | — | — | **Cut 58%–77%** | `Mom` `11.1x -> 4.2x`, `ST_Rev` `44.2x -> 18.4x`, `Illiq` `6.7x -> 1.6x` without losing gross alpha |
| **Beta Neutralization** | Ex-ante beta-neutral leg sizing ($w_L \beta_L = w_S \beta_S$) on volatility legs | `-0.80 -> -0.13` *(Low_Vol)* | `-1.06 -> +0.08` *(Low_Vol)* | 3.9x / 3.6x | Dollar-neutral `Low_Vol` carried hidden `-0.43` to `-0.77` SPY beta; `BAB` improved to `+0.12` IS / `+0.51` OOS |

### 2. Quantifying Pre-Inclusion Survivorship Bias (PIT Entry Mask)

Using Wikipedia's S&P 500 `Date added` history, tradable constituents expanded from **327** (year-end 2015) to **501** (2026). Masking signals strictly before each stock's true inclusion date revealed that apparent mega-cap illiquidity alpha was an artifact of retroactively holding pre-inclusion mid-cap winners (e.g., `SMCI`, `FIX`, `TPL`, `EME`, `AXON`):

| Factor (`21d`, `0.90/0.75` Buffer) | IS Unmasked Net SR | IS PIT-Masked Net SR | IS Bias Drop | OOS Unmasked Net SR | OOS PIT-Masked Net SR |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Illiq (Amihud)** | 1.04 | **0.06** | **-0.98** | 0.98 | **0.05** |
| **Mom (12m–10d)** | -0.18 | **-0.39** | **-0.21** | 0.61 | **0.22** |
| **ST_Rev (21d)** | 0.27 | **0.30** | +0.04 | -0.37 | **-0.10** |
| **Low_Vol (60d)** | -0.80 | **-0.60** | +0.21 | -1.06 | **-0.54** |
| **Mom_LowVol** | -0.57 | **-0.53** | +0.04 | -0.32 | **-0.20** |

*Note: Entry masking eliminates look-ahead inclusion bias; historical delisting/exit bias remains an inherent limitation of free Yahoo Finance equity data.*

### 3. Survivorship-Free 38-ETF Multi-Asset Extension (2016–2026)

To remove both entry and exit bias completely, the engine was ported to **38 liquid, long-lived ETFs** across US sectors, US styles, international equity markets, fixed income, commodities, and FX (all active prior to 2013), trading 5 sleeves: asset-class risk-budgeted **Macro CTA Trend** plus strictly within-group **US Sector Momentum, International Equity Momentum, Fixed-Income Momentum, and US Sector Residual Reversal**.

| Strategy (`5 bps` TC, `30 bps` Borrow, Excess over `^IRX`) | Window | CAGR | Ann. Vol | Excess Sharpe | Max DD | Beta | Ann. Alpha ($t$) | DSR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ERC Risk-Parity (Net)** | IS (`2016-03` to `2023-12`) | 1.35% | 8.02% | **0.01** | -22.93% | 0.07 | -0.83% (-0.29) | 0.08 |
| **ERC Risk-Parity (Net)** | OOS (`2024-01` to `2026-11`) | 4.60% | 8.49% | **0.07** | -8.98% | 0.21 | -2.15% (-0.47) | 0.09 |
| **Reg-SLSQP (Net)** | OOS (`2024-01` to `2026-11`) | 3.02% | 8.85% | **-0.10** | -10.46% | 0.27 | -4.36% (-0.96) | 0.05 |
| **SPY Benchmark** | OOS (`2024-01` to `2026-11`) | 17.40% | 16.09% | **0.81** | -18.76% | 1.00 | 0.00% (0.00) | 0.92 |

- **What Worked:** `Macro_CTA` was the lone sleeve positive across both regimes (`+0.16` IS / `+0.56` OOS Net SR), and the ERC book delivered **+15.5% net in 2022** while SPY fell `-18.2%`.
- **Why Rejected:** All four within-group ETF relative-value sleeves posted negative in-sample net Sharpe ratios (`-0.03` to `-0.44`), and combined turnover (`19x–21x`) consumed gross excess returns. Consistent with strict OOS discipline, the locked `2024–2026` test window was not re-optimized after inspection.

![Multi-Asset ETF Design B Diagnostics](figures/etf_design_b_results.png)

---

## Reproducing the Results

```bash
pip install -r requirements.txt
python src/01_download_data.py
python src/02_sp500_bias_audit.py
python src/03_etf_cta_rv_backtest.py