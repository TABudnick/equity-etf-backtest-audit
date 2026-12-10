# Multi-Factor Equity & ETF Backtest Audit: Quantifying Bias, Turnover Friction, and Universe Effects

## Executive Summary

Naive cross-sectional equity backtests built on free daily OHLCV data often produce inflated Sharpe ratios (>1.5) that break down in live trading. This repository documents an end-to-end audit of a systematic market-neutral multi-factor S&P 500 equity strategy—and a subsequent survivorship-free 38-ETF multi-asset extension—built in Python.

**Core Research Result:** An initial walk-forward S&P 500 multi-factor strategy posting a **1.52 net Sharpe ratio and 17.5% annualized alpha** degraded to negative or near-zero economic edge once four institutional backtest controls were enforced:
1. **Exact stock-level turnover and short-borrow accounting** (replacing factor-weight-only fee approximations).
2. **Strictly causal rolling volatility targeting** (removing full-sample variance look-ahead).
3. **Point-in-time (PIT) S&P 500 entry masking** (exposing a **-0.97 in-sample / -1.00 out-of-sample Sharpe pre-inclusion bias** in Amihud illiquidity and driving the combined PIT-masked walk-forward portfolio to **-0.58 IS / -0.59 OOS net excess Sharpe**).
4. **Strict chronological In-Sample / Out-of-Sample separation** paired with Deflated Sharpe Ratio (DSR) and CAPM alpha $t$-statistics.

Because neither the cleaned S&P 500 equity book nor the survivorship-free 38-ETF CTA + within-group relative-value book cleared the in-sample deployment threshold net of costs, **the strategy was rejected for live deployment**. The repository is preserved as a reusable, leak-free Python backtesting framework and empirical bias-audit benchmark.

---

## Backtest Engine Architecture

All final experiments are executed on a strictly causal, vectorized + exact-drift Python engine (`src/`), with a full step-by-step walkthrough in `notebooks/research_walkthrough.ipynb`:
- **Sample Partition:** Strictly chronological **In-Sample** (scored `2017-03` to `2023-12` for S&P 500 after `2015–2017` warmup; `2016-03` to `2023-12` for 38-ETF after `2013–2016` warmup) for hyperparameter selection, and **Locked Out-of-Sample (`2024-01` to `2026-11`)** for untouched evaluation.
- **Signal Lag & Weight Drift:** All signals are computed at close $t-1$ and trade into day $t$ returns; stock/ETF weights drift daily via $w_t \leftarrow w_t (1 + r_t) / (1 + R_{\text{net}, t})$.
- **Position-Level Friction:** Models two-way asset-level notional turnover ($\sum_i \vert{}w_{i,t}^{\text{target}} - w_{i,t^-}\vert{}$) at **10 bps** (equities) or **5 bps** (liquid ETFs), plus **40 bps** (equities) / **30 bps** (ETFs) annualized short-borrow costs. The 38-ETF engine models daily cash-collateral financing using 13-week US T-bill yields (`^IRX`), while the S&P 500 audit evaluates excess benchmark returns against static `2.0%` IS / `4.5%` OOS risk-free rates.
- **Turnover Suppression:** Implements rank hysteresis buffering (enter top/bottom decile, hold until outside top/bottom quartile) and position-level execution deadbands (`0.5%` NAV in the ETF engine).
- **Stabilized Allocation:** Replaces unconstrained Max-Sharpe SLSQP with **Ledoit-Wolf covariance shrinkage**, **Equal Risk Contribution (ERC)** risk parity, and L2/turnover-regularized optimization under explicit gross-leverage caps.

---

## Empirical Audit Findings

### 1. Eliminating Backtest Inflation (S&P 500, 2015–2026)

| Audit Stage | Key Methodological Change | IS Net Sharpe | OOS Net Sharpe | 2-Way Turnover | Diagnostic Takeaway |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Baseline (Flawed)** | Factor-level fees only, full-sample vol scaling, 1-day reversal, unmasked 2026 tickers (`2020–2026`) | 1.52 *(full)* | — | Undercounted | 1-day reversal generated hidden daily stock churn; full-sample std leaked future volatility |
| **Refactored Engine (Unmasked)** | Exact stock-level drift & 10 bps TC, 40 bps borrow, causal 60d vol, Ledoit-Wolf SLSQP (`17–23` IS / `24–26` OOS) | **-0.04** | **+1.35** | 30.8x / 17.0x | Fails deployment bar: in-sample net returns turned negative after stock-level friction |
| **Turnover Control** | Added `0.90 / 0.75` rank hysteresis buffer + `21d` cadence (`2017–2023` IS) | — | — | **Cut 58%–77%** | `Mom` `11.1x -> 4.2x`, `ST_Rev` `44.2x -> 18.4x`, `Illiq` `6.7x -> 1.6x`; improved Gross SR on `ST_Rev` (`0.37 -> 0.46`) and `Illiq` (`0.94 -> 1.10`) |
| **PIT-Masked Walk-Forward** | Added Wikipedia PIT entry mask to buffered 5-factor `21d` Ledoit-Wolf SLSQP (`L2=2.0`) | **-0.58** | **-0.59** | 17.4x / 13.2x | Negative net CAGR in both windows (`-5.63%` IS / `-4.13%` OOS); trailed static Equal-Weight (`-0.39` IS / `-0.21` OOS) |

*Note: Single-factor diagnostics also revealed substantial hidden negative market beta (`-0.34` to `-0.77` vs. SPY) inside dollar-neutral `Low_Vol`.*

### 2. Quantifying Pre-Inclusion Survivorship Bias (PIT Entry Mask)

Using Wikipedia's S&P 500 `Date added` history, tradable constituents expanded from **327** (year-end 2015) to **501** (2026). Masking signals strictly prior to each stock's index inclusion date revealed that apparent mega-cap illiquidity alpha was driven by retroactively holding pre-inclusion mid-cap winners (e.g., `SMCI`, `FIX`, `TPL`, `EME`, `AXON`):

| Factor (`21d`, `0.90/0.75` Buffer) | IS Unmasked Net SR | IS PIT-Masked Net SR | IS Bias Drop | OOS Unmasked Net SR | OOS PIT-Masked Net SR | OOS Bias Drop |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Illiq (Amihud)** | 1.03 | **0.06** | **-0.97** | 1.00 | **0.00** | **-1.00** |
| **Mom (12m–10d)** | -0.17 | **-0.39** | **-0.22** | 0.65 | **0.27** | **-0.38** |
| **ST_Rev (21d)** | 0.26 | **0.30** | +0.04 | -0.29 | **-0.05** | +0.25 |
| **Low_Vol (60d)** | -0.80 | **-0.60** | +0.20 | -1.08 | **-0.58** | +0.50 |
| **Mom_LowVol** | -0.55 | **-0.53** | +0.02 | -0.32 | **-0.20** | +0.12 |

#### Combined S&P 500 PIT-Masked Walk-Forward Portfolio (`252d` Lookback, `21d` Rebalance)

| Strategy (`10 bps` TC, `40 bps` Borrow) | Window | CAGR | Ann. Vol | Excess SR | Max DD | Beta | Ann. Alpha | Turn (x) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SLSQP (Net)** | IS (`2017-03` to `2023-12`) | -5.63% | 9.20% | **-0.58** | -38.56% | -0.09 | -4.29% | 17.40x |
| **Equal-Weight (Net)** | IS (`2017-03` to `2023-12`) | -2.90% | 6.92% | **-0.39** | -18.44% | -0.12 | -1.29% | 11.11x |
| **SLSQP (Net)** | OOS (`2024-01` to `2026-11`) | -4.13% | 6.80% | **-0.59** | -14.42% | -0.02 | -3.67% | 13.16x |
| **Equal-Weight (Net)** | OOS (`2024-01` to `2026-11`) | -1.65% | 6.85% | **-0.21** | -15.81% | -0.22 | +1.35% | 9.20x |
| **SPY Benchmark** | OOS (`2024-01` to `2026-11`) | 17.40% | 16.09% | **0.80** | -18.76% | 1.00 | 0.00% | — |

*Note: Entry masking removes look-ahead inclusion bias; historical delisting/exit bias remains an inherent limitation of free Yahoo Finance equity data.*

### 3. Survivorship-Free 38-ETF Multi-Asset Extension (2016–2026)

To remove both entry and exit bias, the engine was ported to **38 liquid, long-lived ETFs** (37 active risk ETFs, excluding `SHY` as the T-bill proxy) across US sectors, US styles, international equity markets, fixed income, commodities, and FX (all active prior to 2013), trading 5 sleeves: asset-class risk-budgeted **Macro CTA Trend** plus strictly within-group **US Sector Momentum, International Equity Momentum, Fixed-Income Momentum, and US Sector Residual Reversal**.

| Strategy (`5 bps` TC, `30 bps` Borrow, Excess over `^IRX`) | Window | CAGR | Ann. Vol | Excess Sharpe | Max DD | Beta | Ann. Alpha ($t$) | DSR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ERC Risk-Parity (Net)** | IS (`2016-03` to `2023-12`) | 1.35% | 8.02% | **0.01** | -22.93% | 0.07 | -0.83% (-0.29) | 0.08 |
| **Reg-SLSQP (Net)** | IS (`2016-03` to `2023-12`) | 2.25% | 9.28% | **0.11** | -19.93% | 0.13 | -0.73% (-0.23) | 0.13 |
| **Equal-Weight (Net)** | IS (`2016-03` to `2023-12`) | 0.70% | 8.46% | **-0.06** | -24.54% | 0.09 | -1.73% (-0.58) | 0.43 |
| **ERC Risk-Parity (Net)** | OOS (`2024-01` to `2026-11`) | 4.60% | 8.49% | **0.07** | -8.98% | 0.21 | -2.15% (-0.47) | 0.09 |
| **Reg-SLSQP (Net)** | OOS (`2024-01` to `2026-11`) | 3.02% | 8.85% | **-0.10** | -10.46% | 0.27 | -4.36% (-0.96) | 0.05 |
| **Equal-Weight (Net)** | OOS (`2024-01` to `2026-11`) | 4.95% | 8.74% | **0.11** | -9.12% | 0.23 | -2.01% (-0.43) | 0.57 |
| **SPY Benchmark** | OOS (`2024-01` to `2026-11`) | 17.40% | 16.09% | **0.81** | -18.76% | 1.00 | 0.00% (0.00) | 0.92 |

- **What Worked:** `Macro_CTA` was the lone sleeve positive across both regimes (`+0.16` IS / `+0.56` OOS Net SR), and the ERC book delivered **+15.5% net in 2022** while SPY fell `-18.2%`.
- **Why Rejected:** All four within-group ETF relative-value sleeves posted negative in-sample net Sharpe ratios (`-0.03` to `-0.44`), and combined turnover (`19x–21x`) consumed gross excess returns. Consistent with strict OOS discipline, the locked `2024–2026` test window was not re-optimized after inspection.

![Multi-Asset ETF Design B Diagnostics](figures/etf_design_b_results.png)

---

## Reproducing the Results

Run the full pipeline from the repository root, or step through `notebooks/research_walkthrough.ipynb`:

```bash
pip install -r requirements.txt
python src/01_download_data.py
python src/02_sp500_bias_audit.py
python src/03_etf_cta_rv_backtest.py
```

## Tech Stack
Python 3.11 • `pandas` • `NumPy` • `SciPy` (`SLSQP`) • `scikit-learn` (`LedoitWolf`) • `yfinance` • `Matplotlib`