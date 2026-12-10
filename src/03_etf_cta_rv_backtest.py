"""Survivorship-Free 38-ETF Multi-Asset CTA Trend & Within-Group RV Backtest (Design B).

Evaluates 5 orthogonal sleeves across 37 active ETFs (excluding SHY T-bill proxy):
  1. Macro_CTA   - Continuous multi-horizon EWMA trend (16/64, 32/128, 64/256) with explicit
                   macro risk budgets (15% US Eq / 15% Intl Eq / 30% FI / 30% Cmdty / 10% FX).
  2. US_Sec_Mom  - Within-group US GICS sector vol-adjusted momentum (beta-neutral).
  3. Intl_RV_Mom - Within-group international country vol-adjusted momentum (beta-neutral).
  4. FI_RV_Mom   - Within-group fixed-income duration/credit momentum (dollar-neutral).
  5. US_Sec_Rev  - Within-group 10-day residual US sector reversal (beta-neutral).

Allocates across sleeves via walk-forward Ledoit-Wolf Equal Risk Contribution (ERC),
benchmarked against ERC-anchored Regularized SLSQP, Equal-Weight, and SPY, with
exact prime-brokerage ^IRX cash collateral accounting, 5 bps TC, 30 bps borrow,
0.5% NAV execution deadband, CAPM Alpha t-stat, and Deflated Sharpe Ratio (DSR).

Outputs:
  - outputs/etf_grid_search.csv
  - outputs/etf_sleeve_attribution.csv
  - outputs/etf_sleeve_correlations.csv
  - outputs/etf_is_summary.csv
  - outputs/etf_oos_summary.csv
  - outputs/etf_calendar_returns.csv
  - figures/etf_design_b_results.png
"""

from __future__ import annotations

import argparse
import itertools
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.covariance import LedoitWolf

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

# ==========================================
# 1. Universe Definitions & Macro Risk Budgets
# ==========================================
ASSET_GROUPS: Dict[str, List[str]] = {
    "US_Sectors": ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY", "VOX", "VNQ"],
    "US_Style": ["QQQ", "IWM", "IJH", "IWD"],
    "Intl_Equity": ["EWJ", "EWG", "EWU", "EWC", "EWA", "FXI", "EWZ", "EWY", "EWT", "INDA"],
    "Fixed_Income": ["IEF", "TLT", "TIP", "LQD", "HYG", "EMB"],  # SHY excluded (T-bill proxy)
    "Commodities": ["GLD", "SLV", "DBC", "DBA", "DBB"],
    "FX": ["UUP"],
}

MACRO_RISK_BUDGETS: Dict[str, Tuple[List[str], float]] = {
    "US_Equity": (ASSET_GROUPS["US_Sectors"] + ASSET_GROUPS["US_Style"], 0.15),
    "Intl_Equity": (ASSET_GROUPS["Intl_Equity"], 0.15),
    "Fixed_Income": (ASSET_GROUPS["Fixed_Income"], 0.30),
    "Commodities": (ASSET_GROUPS["Commodities"], 0.30),
    "FX": (ASSET_GROUPS["FX"], 0.10),
}


# ==========================================
# 2. Data Loading
# ==========================================
def _resolve_file(filename: str) -> Path:
    candidates = [
        DATA_DIR / filename,
        PROJECT_ROOT / filename,
        Path.cwd() / filename,
        Path.cwd() / "data" / filename,
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Could not find {filename} in {DATA_DIR}, {PROJECT_ROOT}, or {Path.cwd()}. "
        "Run `python src/01_download_data.py --etf-only` first."
    )


def load_etf_data(
    etf_file: str = "ETF_data_d.pk",
    spy_file: str = "SPY_etf_bench.pk",
    irx_file: str = "IRX_rate_d.pk",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    etf_df = pd.read_pickle(_resolve_file(etf_file))
    adj_close = etf_df["Adj Close"].astype(float).ffill(limit=5)
    daily_returns = adj_close.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)

    spy_df = pd.read_pickle(_resolve_file(spy_file))
    spy_adj = spy_df["Adj Close"]
    if isinstance(spy_adj, pd.DataFrame):
        spy_adj = spy_adj.iloc[:, 0]
    spy_returns = spy_adj.astype(float).pct_change(fill_method=None).dropna()

    irx_df = pd.read_pickle(_resolve_file(irx_file))
    irx_close = irx_df["Close"]
    if isinstance(irx_close, pd.DataFrame):
        irx_close = irx_close.iloc[:, 0]
    rf_daily = (
        irx_close.astype(float)
        .reindex(adj_close.index)
        .ffill()
        .bfill()
        .clip(lower=0.0)
        / 100.0
        / 252.0
    )
    return adj_close, daily_returns, spy_returns, rf_daily


# ==========================================
# 3. Continuous Signal & Sleeve Builders
# ==========================================
def compute_asset_betas(
    daily_returns: pd.DataFrame,
    mkt_returns: pd.Series,
    window: int = 126,
) -> pd.DataFrame:
    mkt = mkt_returns.reindex(daily_returns.index)
    mkt_var = mkt.rolling(window, min_periods=60).var()
    cov = daily_returns.rolling(window, min_periods=60).cov(mkt)
    return cov.div(mkt_var, axis=0).clip(-1.5, 3.0)


def build_cta_trend_weights(
    adj_close: pd.DataFrame,
    rf_daily: pd.Series,
    vol_60: pd.DataFrame,
    ewma_pairs: List[Tuple[int, int]] = [(16, 64), (32, 128), (64, 256)],
    vol_floor: float = 0.05,
    forecast_scale: float = 1.5,
) -> pd.DataFrame:
    """Asset-class risk-budgeted continuous EWMA excess-return trend (lagged 1 day)."""
    rf_cum = (1.0 + rf_daily.reindex(adj_close.index).fillna(0.0)).cumprod()
    log_ex_px = np.log(adj_close.div(rf_cum, axis=0).clip(lower=1e-8))
    daily_vol = (vol_60 / np.sqrt(252.0)).clip(lower=vol_floor / np.sqrt(252.0))

    forecasts = []
    for fast, slow in ewma_pairs:
        ema_f = log_ex_px.ewm(span=fast, min_periods=fast).mean()
        ema_s = log_ex_px.ewm(span=slow, min_periods=slow).mean()
        raw_z = (ema_f - ema_s) / (daily_vol * np.sqrt(slow - fast))
        forecasts.append(np.tanh(raw_z * forecast_scale))

    blended_forecast = sum(forecasts) / len(forecasts)
    inv_vol = 1.0 / vol_60.clip(lower=vol_floor)

    w_full = pd.DataFrame(0.0, index=adj_close.index, columns=adj_close.columns)
    for _, (tickers, budget) in MACRO_RISK_BUDGETS.items():
        cols = [c for c in tickers if c in adj_close.columns]
        if not cols:
            continue
        raw_p = blended_forecast[cols] * inv_vol[cols]
        risk_denom = inv_vol[cols].sum(axis=1).replace(0.0, np.nan)
        w_full[cols] += raw_p.div(risk_denom, axis=0).fillna(0.0) * budget

    gross = w_full.abs().sum(axis=1).replace(0.0, np.nan)
    w_norm = w_full.div(gross.clip(lower=0.25), axis=0).fillna(0.0)
    return w_norm.shift(1)


def build_within_group_rv_weights(
    signal: pd.DataFrame,
    group_tickers: List[str],
    vol_60: pd.DataFrame,
    asset_beta: pd.DataFrame,
    all_columns: pd.Index,
    vol_floor: float = 0.05,
    beta_neutral: bool = True,
) -> pd.DataFrame:
    """Strictly within-group continuous relative-value weights (lagged 1 day)."""
    cols = [c for c in group_tickers if c in signal.columns]
    sig_g = signal[cols]
    vol_g = vol_60[cols].clip(lower=vol_floor)
    beta_g = asset_beta[cols].fillna(1.0)

    mu_g = sig_g.mean(axis=1)
    sd_g = sig_g.std(axis=1).replace(0.0, np.nan)
    z_g = sig_g.sub(mu_g, axis=0).div(sd_g, axis=0).clip(-3.0, 3.0)
    score = np.tanh(z_g / 1.5)
    score = score.sub(score.mean(axis=1), axis=0)
    raw_w = score / vol_g

    w_pos = raw_w.clip(lower=0.0).fillna(0.0)
    w_neg = (-raw_w.clip(upper=0.0)).fillna(0.0)
    sum_pos = w_pos.sum(axis=1)
    sum_neg = w_neg.sum(axis=1)
    valid = (sum_pos > 1e-8) & (sum_neg > 1e-8)

    wl_unit = w_pos.div(sum_pos.replace(0.0, np.nan), axis=0).fillna(0.0)
    ws_unit = w_neg.div(sum_neg.replace(0.0, np.nan), axis=0).fillna(0.0)

    if beta_neutral:
        bl = (wl_unit * beta_g).sum(axis=1)
        bs = (ws_unit * beta_g).sum(axis=1)
        can_bal = valid & (bl > 0.15) & (bs > 0.15)
        tl = (bs / (bl + bs + 1e-8)).clip(0.30, 0.70).where(can_bal, 0.5)
        ts = 1.0 - tl
        w_group = wl_unit.mul(tl, axis=0) - ws_unit.mul(ts, axis=0)
    else:
        w_group = 0.5 * wl_unit - 0.5 * ws_unit

    w_group.loc[~valid] = 0.0

    w_full = pd.DataFrame(0.0, index=signal.index, columns=all_columns)
    w_full[cols] = w_group
    return w_full.shift(1)


def _simulate_sleeve(
    target_weights: pd.DataFrame,
    daily_returns: pd.DataFrame,
    rf_daily: pd.Series,
    rebalance_freq: int = 21,
) -> Tuple[np.ndarray, pd.Series]:
    w_tgt_arr = target_weights.fillna(0.0).values
    ret_arr = daily_returns.fillna(0.0).values
    rf_arr = rf_daily.reindex(daily_returns.index).fillna(0.0).values
    T_len, N_len = w_tgt_arr.shape

    gross = np.abs(w_tgt_arr).sum(axis=1)
    valid = np.where(gross > 1e-6)[0]
    start_t = int(valid[0])

    w_hist = np.zeros((T_len, N_len), dtype=float)
    f_ex_ret = np.full(T_len, np.nan, dtype=float)
    w_curr = np.zeros(N_len, dtype=float)

    for t in range(start_t, T_len):
        if (t - start_t) % rebalance_freq == 0 and gross[t] > 1e-6:
            w_curr = w_tgt_arr[t].copy()
        w_hist[t] = w_curr
        net_exp = float(np.sum(w_curr))
        r_ex = float(np.dot(w_curr, ret_arr[t])) - net_exp * rf_arr[t]
        r_tot = r_ex + rf_arr[t]
        f_ex_ret[t] = r_ex
        denom = max(1.0 + r_tot, 0.1)
        w_curr = w_curr * (1.0 + ret_arr[t]) / denom

    return w_hist, pd.Series(f_ex_ret, index=daily_returns.index)


def generate_design_b_sleeves(
    adj_close: pd.DataFrame,
    daily_returns: pd.DataFrame,
    spy_returns: pd.Series,
    rf_daily: pd.Series,
    mom_window: int = 252,
    mom_skip: int = 10,
    rebalance_freq: int = 21,
    vol_floor: float = 0.05,
) -> Tuple[Dict[str, np.ndarray], pd.DataFrame]:
    vol_60 = daily_returns.rolling(60, min_periods=40).std() * np.sqrt(252.0)
    asset_beta = compute_asset_betas(daily_returns, spy_returns, window=126)

    mom_sig = (adj_close.shift(mom_skip) / adj_close.shift(mom_window) - 1.0) / vol_60.clip(lower=vol_floor)

    sec_cols = [c for c in ASSET_GROUPS["US_Sectors"] if c in adj_close.columns]
    sec_ret_10d = adj_close[sec_cols] / adj_close[sec_cols].shift(10) - 1.0
    sec_rev_sig = pd.DataFrame(np.nan, index=adj_close.index, columns=adj_close.columns)
    sec_rev_sig[sec_cols] = -sec_ret_10d.sub(sec_ret_10d.mean(axis=1), axis=0) / vol_60[sec_cols].clip(lower=vol_floor)

    sleeve_targets = {
        "Macro_CTA": build_cta_trend_weights(adj_close, rf_daily, vol_60, vol_floor=vol_floor),
        "US_Sec_Mom": build_within_group_rv_weights(
            mom_sig, ASSET_GROUPS["US_Sectors"], vol_60, asset_beta, adj_close.columns, vol_floor=vol_floor, beta_neutral=True
        ),
        "Intl_RV_Mom": build_within_group_rv_weights(
            mom_sig, ASSET_GROUPS["Intl_Equity"], vol_60, asset_beta, adj_close.columns, vol_floor=vol_floor, beta_neutral=True
        ),
        "FI_RV_Mom": build_within_group_rv_weights(
            mom_sig, ASSET_GROUPS["Fixed_Income"], vol_60, asset_beta, adj_close.columns, vol_floor=vol_floor, beta_neutral=False
        ),
        "US_Sec_Rev": build_within_group_rv_weights(
            sec_rev_sig, ASSET_GROUPS["US_Sectors"], vol_60, asset_beta, adj_close.columns, vol_floor=vol_floor, beta_neutral=True
        ),
    }

    holdings_dict: Dict[str, np.ndarray] = {}
    ret_dict: Dict[str, pd.Series] = {}
    for name, w_df in sleeve_targets.items():
        w_hist, f_ex = _simulate_sleeve(w_df, daily_returns, rf_daily, rebalance_freq=rebalance_freq)
        holdings_dict[name] = w_hist
        ret_dict[name] = f_ex

    return holdings_dict, pd.DataFrame(ret_dict, index=adj_close.index)


# ==========================================
# 4. ERC Risk Parity & Stabilized SLSQP Allocators
# ==========================================
def _erc_weights(cov_matrix: np.ndarray) -> np.ndarray:
    """Equal Risk Contribution (Risk Parity) using Ledoit-Wolf covariance."""
    K = cov_matrix.shape[0]
    w0 = np.ones(K) / K

    def obj(w: np.ndarray) -> float:
        port_var = float(w @ cov_matrix @ w)
        if port_var <= 1e-12:
            return 0.0
        mrc = cov_matrix @ w
        rc = (w * mrc) / port_var
        return float(np.sum((rc - (1.0 / K)) ** 2))

    res = minimize(
        obj,
        x0=w0,
        method="SLSQP",
        bounds=[(0.05, 0.55) for _ in range(K)],
        constraints=({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},),
    )
    if res.success and np.all(np.isfinite(res.x)):
        w = np.clip(res.x, 0.05, 0.55)
        return w / w.sum()
    return w0


def _reg_slsqp_weights(
    window_ret: np.ndarray,
    prev_w: np.ndarray,
    cov_matrix: np.ndarray,
    l2_reg: float = 2.5,
    tc_reg: float = 1.0,
) -> np.ndarray:
    """Max-Sharpe heavily shrunk toward ERC Risk Parity and prior weights."""
    K = window_ret.shape[1]
    w_erc = _erc_weights(cov_matrix)
    mu = window_ret.mean(axis=0) * 252.0

    def obj(w: np.ndarray) -> float:
        pr = float(w @ mu)
        pv = float(np.sqrt(max(w @ cov_matrix @ w, 1e-10)))
        return (
            -pr / pv
            + l2_reg * float(np.sum((w - w_erc) ** 2))
            + tc_reg * float(np.sum((w - prev_w) ** 2))
        )

    res = minimize(
        obj,
        x0=prev_w,
        method="SLSQP",
        bounds=[(0.05, 0.50) for _ in range(K)],
        constraints=({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},),
    )
    if res.success and np.all(np.isfinite(res.x)):
        w = np.clip(res.x, 0.05, 0.50)
        return w / w.sum()
    return w_erc


def run_walk_forward_design_b(
    holdings_dict: Dict[str, np.ndarray],
    factor_excess_returns: pd.DataFrame,
    daily_returns: pd.DataFrame,
    rf_daily: pd.Series,
    lookback: int = 252,
    rebalance_freq: int = 21,
    vol_window: int = 60,
    target_port_vol: float = 0.10,
    bps_cost: float = 0.0005,
    borrow_bps_ann: float = 0.0030,
    l2_reg: float = 2.5,
    tc_reg: float = 1.0,
    trade_buffer: float = 0.005,
    max_gross_leverage: float = 2.5,
    allocation_mode: str = "erc",
) -> Dict[str, object]:
    factor_names = list(factor_excess_returns.columns)
    K = len(factor_names)
    dates = factor_excess_returns.index
    T_len, N_len = daily_returns.shape

    rf_arr = rf_daily.reindex(dates).fillna(0.0).values
    rolling_vol = factor_excess_returns.rolling(vol_window, min_periods=20).std().shift(1) * np.sqrt(252.0)
    vol_scalars = (target_port_vol / rolling_vol.replace(0.0, np.nan)).clip(0.25, 3.0).ffill()
    scaled_factor_ret = factor_excess_returns * vol_scalars

    valid_rows = np.where(scaled_factor_ret.notna().all(axis=1))[0]
    start_t = int(valid_rows[0] + lookback)

    holdings_3d = np.stack([holdings_dict[nm] for nm in factor_names], axis=0)
    vol_scalars_arr = vol_scalars.values
    scaled_ret_arr = scaled_factor_ret.values
    ret_arr = daily_returns.fillna(0.0).values

    gross_total = np.zeros(T_len - start_t)
    net_total = np.zeros(T_len - start_t)
    net_excess = np.zeros(T_len - start_t)
    daily_turnover = np.zeros(T_len - start_t)
    daily_gross_lev = np.zeros(T_len - start_t)
    hist_fac_weights = np.zeros((T_len - start_t, K))

    w_curr = np.zeros(N_len)
    w_fac = np.ones(K) / K
    w_eq = np.ones(K) / K

    for idx, t in enumerate(range(start_t, T_len)):
        turn_t = 0.0
        if idx % rebalance_freq == 0:
            win = scaled_ret_arr[t - lookback : t]
            sigma_lw = LedoitWolf().fit(win).covariance_ * 252.0 + 1e-6 * np.eye(K)

            if allocation_mode == "erc":
                w_fac = _erc_weights(sigma_lw)
            elif allocation_mode == "reg_slsqp":
                w_fac = _reg_slsqp_weights(win, w_fac, sigma_lw, l2_reg=l2_reg, tc_reg=tc_reg)
            elif allocation_mode == "equal_weight":
                w_fac = w_eq.copy()
            else:
                raise ValueError(f"Unknown allocation_mode: {allocation_mode}")

            est_port_vol = float(np.sqrt(max(w_fac @ sigma_lw @ w_fac, 1e-8)))
            div_mult = float(np.clip(target_port_vol / est_port_vol, 0.50, 2.00))

            w_tgt = np.zeros(N_len)
            for k in range(K):
                w_tgt += (div_mult * w_fac[k] * vol_scalars_arr[t, k]) * holdings_3d[k, t]

            gross_exp = float(np.abs(w_tgt).sum())
            if gross_exp > max_gross_leverage:
                w_tgt *= max_gross_leverage / gross_exp

            diff = w_tgt - w_curr
            w_exec = np.where(np.abs(diff) > trade_buffer, w_tgt, w_curr)

            turn_t = float(np.abs(w_exec - w_curr).sum())
            w_curr = w_exec

        net_exp = float(np.sum(w_curr))
        cash_interest = (1.0 - net_exp) * rf_arr[t]
        r_gross = float(np.dot(w_curr, ret_arr[t])) + cash_interest
        short_gross = float(np.abs(np.minimum(w_curr, 0.0)).sum())
        costs = turn_t * bps_cost + short_gross * (borrow_bps_ann / 252.0)

        r_net = r_gross - costs
        gross_total[idx] = r_gross
        net_total[idx] = r_net
        net_excess[idx] = r_net - rf_arr[t]
        daily_turnover[idx] = turn_t
        daily_gross_lev[idx] = float(np.abs(w_curr).sum())
        hist_fac_weights[idx] = w_fac

        denom = max(1.0 + r_net, 0.1)
        w_curr = w_curr * (1.0 + ret_arr[t]) / denom

    out_idx = dates[start_t:]
    return {
        "gross_returns": pd.Series(gross_total, index=out_idx),
        "net_returns": pd.Series(net_total, index=out_idx),
        "excess_net_returns": pd.Series(net_excess, index=out_idx),
        "turnover": pd.Series(daily_turnover, index=out_idx),
        "gross_leverage": pd.Series(daily_gross_lev, index=out_idx),
        "factor_weights": pd.DataFrame(hist_fac_weights, index=out_idx, columns=factor_names),
    }


# ==========================================
# 5. Grid Search, Metrics, Attribution & Plotting
# ==========================================
def run_in_sample_grid_search(
    adj_close: pd.DataFrame,
    daily_returns: pd.DataFrame,
    spy_returns: pd.Series,
    rf_daily: pd.Series,
    param_grid: dict,
    is_eval_start: str,
    is_end_date: str,
    bps_cost: float = 0.0005,
    borrow_bps_ann: float = 0.0030,
) -> pd.DataFrame:
    adj_is = adj_close.loc[:is_end_date]
    ret_is = daily_returns.loc[:is_end_date]
    spy_is = spy_returns.loc[:is_end_date]
    rf_is = rf_daily.loc[:is_end_date]

    total_combos = int(np.prod([len(v) for v in param_grid.values()]))
    print(f"Running In-Sample Grid Search over {total_combos} combinations ({is_eval_start} to {is_end_date})...")

    rows = []
    for mom_w, freq in itertools.product(param_grid["mom_window"], param_grid["rebalance_freq"]):
        h_dict, f_ret = generate_design_b_sleeves(
            adj_is, ret_is, spy_is, rf_is,
            mom_window=mom_w, mom_skip=10, rebalance_freq=freq,
        )
        for lb in param_grid["lookback"]:
            bt = run_walk_forward_design_b(
                h_dict, f_ret, ret_is, rf_is,
                lookback=lb, rebalance_freq=freq,
                bps_cost=bps_cost, borrow_bps_ann=borrow_bps_ann,
                allocation_mode="erc",
            )
            ex = bt["excess_net_returns"].loc[is_eval_start:]
            vol = ex.std() * np.sqrt(252.0)
            sr = (ex.mean() * 252.0) / vol if vol > 0 else 0.0
            rows.append({
                "mom_window": mom_w,
                "rebalance_freq": freq,
                "lookback": lb,
                "is_erc_net_sr": sr,
                "is_ann_turn": bt["turnover"].loc[is_eval_start:].mean() * 252.0,
            })

    return pd.DataFrame(rows).sort_values("is_erc_net_sr", ascending=False).reset_index(drop=True)


def deflated_sharpe_ratio(excess_returns: pd.Series, n_trials: int) -> float:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio."""
    r = excess_returns.dropna()
    T_obs = len(r)
    if T_obs < 30 or r.std() == 0:
        return 0.0
    sr_d = r.mean() / r.std()
    skew = float(r.skew())
    kurt = float(r.kurt() + 3.0)

    euler_gamma = 0.5772156649
    if n_trials > 1:
        z1 = norm.ppf(1.0 - 1.0 / n_trials)
        z2 = norm.ppf(1.0 - 1.0 / (n_trials * np.e))
        sr0_d = np.sqrt(1.0 / T_obs) * ((1.0 - euler_gamma) * z1 + euler_gamma * z2)
    else:
        sr0_d = 0.0

    denom = np.sqrt(max(1.0 - skew * sr_d + ((kurt - 1.0) / 4.0) * (sr_d ** 2), 1e-8))
    return float(norm.cdf((sr_d - sr0_d) * np.sqrt(T_obs - 1.0) / denom))


def compute_metrics(
    total_returns: pd.Series,
    mkt_returns: pd.Series,
    rf_daily: pd.Series,
    n_trials: int = 1,
    turnover: pd.Series | None = None,
    gross_lev: pd.Series | None = None,
) -> Dict[str, float]:
    aligned = pd.concat([total_returns, mkt_returns, rf_daily], axis=1).dropna()
    r, m, rf = aligned.iloc[:, 0], aligned.iloc[:, 1], aligned.iloc[:, 2]
    r_ex, m_ex = r - rf, m - rf

    cum = (1.0 + r).cumprod()
    tot_ret = float(cum.iloc[-1] - 1.0)
    cagr = float((1.0 + tot_ret) ** (252.0 / len(r)) - 1.0)
    ann_vol = float(r.std() * np.sqrt(252.0))
    sharpe = float((r_ex.mean() * 252.0) / (r_ex.std() * np.sqrt(252.0))) if r_ex.std() > 0 else 0.0
    max_dd = float((cum / cum.cummax() - 1.0).min())

    var_m = float(np.var(m_ex, ddof=1))
    beta = float(np.cov(r_ex, m_ex)[0, 1] / var_m) if var_m > 0 else 0.0
    alpha_d = float(r_ex.mean() - beta * m_ex.mean())
    resid = r_ex - (alpha_d + beta * m_ex)
    resid_std = float(resid.std(ddof=2))
    alpha_t = 0.0 if resid_std < 1e-10 else alpha_d / (resid_std / np.sqrt(len(r_ex)))

    out = {
        "Total Ret%": tot_ret * 100,
        "CAGR%": cagr * 100,
        "Ann Vol%": ann_vol * 100,
        "Excess SR": sharpe,
        "Max DD%": max_dd * 100,
        "Beta": beta,
        "Ann Alpha%": alpha_d * 252 * 100,
        "Alpha t": alpha_t,
        "DSR": deflated_sharpe_ratio(r_ex, n_trials=n_trials),
    }
    if turnover is not None:
        out["Turn(x)"] = float(turnover.reindex(r.index).mean() * 252.0)
    if gross_lev is not None:
        out["Gross Lev"] = float(gross_lev.reindex(r.index).mean())
    return out


def print_summary_table(
    label: str,
    erc_bt: dict,
    slsqp_bt: dict,
    ew_bt: dict,
    spy_ret: pd.Series,
    rf_daily: pd.Series,
    start_date: str,
    end_date: str,
    n_trials: int,
) -> pd.DataFrame:
    erc_g = erc_bt["gross_returns"].loc[start_date:end_date]
    erc_n = erc_bt["net_returns"].loc[start_date:end_date]
    sl_n = slsqp_bt["net_returns"].loc[start_date:end_date]
    ew_n = ew_bt["net_returns"].loc[start_date:end_date]
    mkt = spy_ret.reindex(erc_n.index).fillna(0.0)

    rows = {
        "ERC Risk-Parity (Gross)": compute_metrics(erc_g, mkt, rf_daily, n_trials=n_trials, turnover=erc_bt["turnover"], gross_lev=erc_bt["gross_leverage"]),
        "ERC Risk-Parity (Net)": compute_metrics(erc_n, mkt, rf_daily, n_trials=n_trials, turnover=erc_bt["turnover"], gross_lev=erc_bt["gross_leverage"]),
        "Reg-SLSQP (Net)": compute_metrics(sl_n, mkt, rf_daily, n_trials=n_trials, turnover=slsqp_bt["turnover"], gross_lev=slsqp_bt["gross_leverage"]),
        "Equal-Weight (Net)": compute_metrics(ew_n, mkt, rf_daily, n_trials=1, turnover=ew_bt["turnover"], gross_lev=ew_bt["gross_leverage"]),
        "SPY Benchmark": compute_metrics(mkt, mkt, rf_daily, n_trials=1),
    }
    summary_df = pd.DataFrame(rows).T.round(2)
    print(f"\n{'=' * 116}")
    print(f"  {label} ({erc_n.index[0].date()} to {erc_n.index[-1].date()})")
    print(f"{'=' * 116}")
    print(summary_df.to_string())
    return summary_df


def print_sleeve_attribution(
    holdings_dict: Dict[str, np.ndarray],
    factor_excess_returns: pd.DataFrame,
    daily_returns: pd.DataFrame,
    spy_returns: pd.Series,
    rf_daily: pd.Series,
    is_range: Tuple[str, str],
    oos_range: Tuple[str, str],
    bps_cost: float = 0.0005,
    borrow_bps_ann: float = 0.0030,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    mkt_ex = spy_returns - rf_daily.reindex(spy_returns.index).fillna(0.0)
    rows = []
    for name in factor_excess_returns.columns:
        w_arr = holdings_dict[name]
        w_diff = np.vstack([np.zeros((1, w_arr.shape[1])), np.abs(np.diff(w_arr, axis=0))])
        turn_s = pd.Series(w_diff.sum(axis=1), index=daily_returns.index)
        short_s = pd.Series(np.abs(np.minimum(w_arr, 0.0)).sum(axis=1), index=daily_returns.index)
        g_ex = factor_excess_returns[name]
        n_ex = g_ex - turn_s * bps_cost - short_s * (borrow_bps_ann / 252.0)

        row = {"Sleeve": name}
        for tag, (s, e) in [("IS", is_range), ("OOS", oos_range)]:
            al = pd.concat([g_ex, n_ex, turn_s, mkt_ex], axis=1).loc[s:e].dropna()
            gg, nn, tt, mm = al.iloc[:, 0], al.iloc[:, 1], al.iloc[:, 2], al.iloc[:, 3]
            row[f"{tag} GrossSR"] = (gg.mean() * 252) / (gg.std() * np.sqrt(252))
            row[f"{tag} NetSR"] = (nn.mean() * 252) / (nn.std() * np.sqrt(252))
            row[f"{tag} Turn"] = tt.mean() * 252
            row[f"{tag} Beta"] = np.cov(nn, mm)[0, 1] / np.var(mm, ddof=1)
        rows.append(row)

    attr_df = pd.DataFrame(rows).set_index("Sleeve").round(2)
    corr_df = factor_excess_returns.loc[is_range[0] : is_range[1]].corr().round(2)

    print("\n=== INDIVIDUAL SLEEVE ATTRIBUTION (EXCESS OVER ^IRX, AFTER 5 BPS TC + 30 BPS BORROW) ===")
    print(attr_df.to_string())
    print("\n=== IN-SAMPLE SLEEVE CORRELATION MATRIX ===")
    print(corr_df.to_string())
    return attr_df, corr_df


def plot_diagnostics(
    erc_bt: dict,
    slsqp_bt: dict,
    ew_bt: dict,
    spy_ret: pd.Series,
    oos_split_date: str,
    save_path: Path,
    show: bool = False,
) -> None:
    erc_n = erc_bt["net_returns"]
    sl_n = slsqp_bt["net_returns"]
    ew_n = ew_bt["net_returns"]
    mkt = spy_ret.reindex(erc_n.index).fillna(0.0)
    split_ts = pd.Timestamp(oos_split_date)

    fig, axes = plt.subplots(3, 1, figsize=(12, 13))

    (1 + erc_n.loc[oos_split_date:]).cumprod().plot(ax=axes[0], label="ERC Risk-Parity (Net)", linewidth=2.2)
    (1 + sl_n.loc[oos_split_date:]).cumprod().plot(ax=axes[0], label="Reg-SLSQP (Net)", linewidth=1.8)
    (1 + ew_n.loc[oos_split_date:]).cumprod().plot(ax=axes[0], label="Equal-Weight (Net)", linestyle="--")
    (1 + mkt.loc[oos_split_date:]).cumprod().plot(ax=axes[0], label="SPY Benchmark", alpha=0.7)
    axes[0].set_title("Design B: Locked Out-of-Sample Growth of $1 (Multi-Asset CTA + Within-Group RV)")
    axes[0].set_ylabel("Portfolio Value ($)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    for lbl, ser in [("ERC Risk-Parity (Net)", erc_n), ("Reg-SLSQP (Net)", sl_n), ("SPY Benchmark", mkt)]:
        c = (1 + ser).cumprod()
        (c / c.cummax() - 1.0).plot(ax=axes[1], label=lbl, alpha=0.9 if lbl != "SPY Benchmark" else 0.5)
    axes[1].axvline(split_ts, color="red", linestyle="--", label="IS / OOS Split")
    axes[1].set_title("Full-Sample Underwater Drawdown (2016-2026)")
    axes[1].set_ylabel("Drawdown")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    erc_bt["factor_weights"].plot(ax=axes[2], linewidth=1.6)
    axes[2].axvline(split_ts, color="red", linestyle="--", label="IS / OOS Split")
    axes[2].set_title("Walk-Forward Ledoit-Wolf ERC Risk-Parity Sleeve Weights")
    axes[2].set_ylabel("Sleeve Weight")
    axes[2].legend(loc="center left", bbox_to_anchor=(1, 0.5))
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"Saved chart to: {save_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)


# ==========================================
# 6. Main Execution Pipeline
# ==========================================
def main() -> None:
    parser = argparse.ArgumentParser(description="Run 38-ETF Multi-Asset CTA + Within-Group RV backtest.")
    parser.add_argument("--show", action="store_true", help="Display matplotlib windows interactively.")
    args = parser.parse_args()

    IS_EVAL_START = "2016-03-01"
    IS_END_DATE = "2023-12-31"
    OOS_START_DATE = "2024-01-01"
    BPS_COST = 0.0005
    BORROW_BPS_ANN = 0.0030

    out_dir = PROJECT_ROOT / "outputs"
    fig_dir = PROJECT_ROOT / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    adj_close, daily_returns, spy_returns, rf_daily = load_etf_data()
    oos_end_str = str(adj_close.index[-1].date())

    param_grid = {
        "mom_window": [126, 252],
        "rebalance_freq": [10, 21],
        "lookback": [252, 504],
    }
    n_trials = int(np.prod([len(v) for v in param_grid.values()]))

    grid_df = run_in_sample_grid_search(
        adj_close, daily_returns, spy_returns, rf_daily,
        param_grid=param_grid,
        is_eval_start=IS_EVAL_START,
        is_end_date=IS_END_DATE,
        bps_cost=BPS_COST,
        borrow_bps_ann=BORROW_BPS_ANN,
    )
    print("\nAll 8 In-Sample Parameter Sets (Ranked by ERC Excess Net Sharpe):")
    print(grid_df.round(3).to_string(index=False))

    best = grid_df.iloc[0]
    best_mom_w = int(best["mom_window"])
    best_freq = int(best["rebalance_freq"])
    best_lb = int(best["lookback"])

    h_dict, f_ret = generate_design_b_sleeves(
        adj_close, daily_returns, spy_returns, rf_daily,
        mom_window=best_mom_w, mom_skip=10, rebalance_freq=best_freq,
    )

    attr_df, corr_df = print_sleeve_attribution(
        h_dict, f_ret, daily_returns, spy_returns, rf_daily,
        is_range=(IS_EVAL_START, IS_END_DATE),
        oos_range=(OOS_START_DATE, oos_end_str),
        bps_cost=BPS_COST, borrow_bps_ann=BORROW_BPS_ANN,
    )

    erc_bt = run_walk_forward_design_b(
        h_dict, f_ret, daily_returns, rf_daily,
        lookback=best_lb, rebalance_freq=best_freq,
        bps_cost=BPS_COST, borrow_bps_ann=BORROW_BPS_ANN,
        allocation_mode="erc",
    )
    slsqp_bt = run_walk_forward_design_b(
        h_dict, f_ret, daily_returns, rf_daily,
        lookback=best_lb, rebalance_freq=best_freq,
        bps_cost=BPS_COST, borrow_bps_ann=BORROW_BPS_ANN,
        allocation_mode="reg_slsqp",
    )
    ew_bt = run_walk_forward_design_b(
        h_dict, f_ret, daily_returns, rf_daily,
        lookback=best_lb, rebalance_freq=best_freq,
        bps_cost=BPS_COST, borrow_bps_ann=BORROW_BPS_ANN,
        allocation_mode="equal_weight",
    )

    is_summary_df = print_summary_table(
        "IN-SAMPLE PERFORMANCE (USED FOR TUNING)",
        erc_bt, slsqp_bt, ew_bt, spy_returns, rf_daily,
        IS_EVAL_START, IS_END_DATE, n_trials=n_trials,
    )
    oos_summary_df = print_summary_table(
        "LOCKED OUT-OF-SAMPLE PERFORMANCE (UNTOUCHED TEST SET)",
        erc_bt, slsqp_bt, ew_bt, spy_returns, rf_daily,
        OOS_START_DATE, oos_end_str, n_trials=n_trials,
    )

    erc_active = erc_bt["net_returns"].loc[IS_EVAL_START:]
    sl_active = slsqp_bt["net_returns"].loc[IS_EVAL_START:]
    ew_active = ew_bt["net_returns"].loc[IS_EVAL_START:]
    spy_active = spy_returns.reindex(erc_active.index)

    yr = pd.DataFrame({
        "ERC_Net%": (1 + erc_active).groupby(erc_active.index.year).prod().sub(1).mul(100),
        "SLSQP_Net%": (1 + sl_active).groupby(sl_active.index.year).prod().sub(1).mul(100),
        "EW_Net%": (1 + ew_active).groupby(ew_active.index.year).prod().sub(1).mul(100),
        "SPY%": (1 + spy_active).groupby(spy_active.index.year).prod().sub(1).mul(100),
    })
    print("\n=== CALENDAR-YEAR TOTAL RETURNS (%) ===")
    print(yr.round(1).to_string())

    # Export all summary tables as CSVs
    grid_df.round(3).to_csv(out_dir / "etf_grid_search.csv", index=False)
    attr_df.to_csv(out_dir / "etf_sleeve_attribution.csv", index_label="Sleeve")
    corr_df.to_csv(out_dir / "etf_sleeve_correlations.csv", index_label="Sleeve")
    is_summary_df.to_csv(out_dir / "etf_is_summary.csv", index_label="Strategy")
    oos_summary_df.to_csv(out_dir / "etf_oos_summary.csv", index_label="Strategy")
    yr.round(2).to_csv(out_dir / "etf_calendar_returns.csv", index_label="Year")
    print(f"\nSaved ETF backtest CSVs to: {out_dir}")

    plot_diagnostics(
        erc_bt, slsqp_bt, ew_bt, spy_returns,
        oos_split_date=OOS_START_DATE,
        save_path=fig_dir / "etf_design_b_results.png",
        show=args.show,
    )


if __name__ == "__main__":
    main()
