"""S&P 500 Multi-Factor Equity Backtest Audit: Turnover, PIT Entry Mask & Walk-Forward Engine.

Runs three empirical audit stages on the 2015-2026 S&P 500 equity dataset:
  1. Single-factor turnover & rank hysteresis buffer diagnostics (10d vs 21d, 0.90/0.75 buffer).
  2. Pre-inclusion survivorship bias ablation using Wikipedia's S&P 500 `Date added` history.
  3. Strictly causal walk-forward Ledoit-Wolf + L2 SLSQP backtest vs Equal-Weight and SPY,
     with exact stock-level weight drift, two-way turnover fees (10 bps), and borrow costs (40 bps).

Outputs:
  - outputs/sp500_turnover_diagnostic.csv
  - outputs/sp500_pit_ablation.csv
  - outputs/sp500_grid_search.csv
  - outputs/sp500_is_summary.csv
  - outputs/sp500_oos_summary.csv
  - figures/sp500_drawdown_weights.png
"""

from __future__ import annotations

import argparse
import io
import itertools
import warnings
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
WIKI_SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    )
}


# ==========================================
# 1. Data Loading & Point-in-Time Entry Mask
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
        "Run `python src/01_download_data.py --sp500-only` first."
    )


def load_sp500_data(
    ticker_file: str = "SP500_data_d.pk",
    mkt_file: str = "SPY_data_d.pk",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series]:
    """Loads OHLCV data without dropping tickers based on full-sample history."""
    df_full = pd.read_pickle(_resolve_file(ticker_file))
    close = df_full["Close"].astype(float).ffill(limit=5)
    volume = df_full["Volume"].astype(float).ffill(limit=5)
    daily_returns = close.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)

    mkt_full = pd.read_pickle(_resolve_file(mkt_file))
    mkt_close = mkt_full["Close"]
    if isinstance(mkt_close, pd.DataFrame):
        mkt_close = mkt_close.iloc[:, 0]
    market_returns = mkt_close.astype(float).pct_change(fill_method=None).dropna()
    return close, volume, daily_returns, market_returns


def get_sp500_metadata(
    csv_filename: str = "sp500_companies.csv",
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Loads cached S&P 500 metadata or fetches it from Wikipedia."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = DATA_DIR / csv_filename
    if csv_path.exists() and not force_refresh:
        meta_df = pd.read_csv(csv_path)
        if {"Symbol", "Date added"}.issubset(meta_df.columns):
            return meta_df

    resp = requests.get(WIKI_SP500_URL, headers=HTTP_HEADERS, timeout=20)
    resp.raise_for_status()
    tables = pd.read_html(io.StringIO(resp.text), attrs={"id": "constituents"})
    meta_df = tables[0]
    meta_df.to_csv(csv_path, index=False)
    return meta_df


def build_pit_entry_mask(
    dates: pd.DatetimeIndex,
    tickers: pd.Index,
    meta_df: pd.DataFrame,
    symbol_col: str = "Symbol",
    date_col: str = "Date added",
) -> pd.DataFrame:
    """Returns a (T x N) boolean DataFrame True iff ticker had joined S&P 500 by date t."""
    meta = meta_df[[symbol_col, date_col]].copy()
    meta["ticker"] = (
        meta[symbol_col].astype(str).str.strip().str.replace(".", "-", regex=False)
    )
    extracted = meta[date_col].astype(str).str.extract(r"(\d{4}-\d{2}-\d{2})")[0]
    meta["entry_dt"] = pd.to_datetime(extracted, errors="coerce")

    entry_map = meta.groupby("ticker")["entry_dt"].min()
    aligned_entries = entry_map.reindex(tickers).fillna(pd.Timestamp("1900-01-01"))

    dates_arr = pd.to_datetime(dates).to_numpy(dtype="datetime64[ns]")[:, None]
    entries_arr = pd.to_datetime(aligned_entries).to_numpy(dtype="datetime64[ns]")[None, :]
    return pd.DataFrame(dates_arr >= entries_arr, index=dates, columns=tickers)


# ==========================================
# 2. Signal Construction & Single-Factor Simulator
# ==========================================
def build_raw_signals(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    daily_returns: pd.DataFrame,
    mom_skip: int = 10,
    mom_window: int = 252,
    rev_window: int = 21,
) -> Dict[str, pd.DataFrame]:
    """Builds 5 OHLCV equity signals (Momentum, Reversal, Low-Vol, Amihud Illiquidity, Interaction)."""
    valid_px = close.notna()
    dollar_vol = (close * volume).replace(0.0, np.nan)

    mom_sig = (close.shift(mom_skip) / close.shift(mom_window) - 1.0).where(valid_px)
    rev_sig = (-(close / close.shift(rev_window) - 1.0)).where(valid_px)
    low_vol_sig = (-daily_returns.rolling(60, min_periods=40).std()).where(valid_px)
    illiq_sig = (
        (daily_returns.abs() / dollar_vol).rolling(21, min_periods=15).mean()
    ).where(valid_px)

    r_mom = mom_sig.rank(axis=1, pct=True)
    r_low_vol = low_vol_sig.rank(axis=1, pct=True)
    mom_low_vol_sig = ((r_mom + r_low_vol) / 2.0).where(r_mom.notna() & r_low_vol.notna())

    return {
        "Mom": mom_sig,
        "ST_Rev": rev_sig,
        "Low_Vol": low_vol_sig,
        "Illiq": illiq_sig,
        "Mom_LowVol": mom_low_vol_sig,
    }


def simulate_factor_with_buffer(
    signal: pd.DataFrame,
    daily_returns: pd.DataFrame,
    pit_mask: pd.DataFrame | None = None,
    entry_thresh: float = 0.90,
    exit_thresh: float = 0.75,
    rebalance_freq: int = 21,
    bps_cost: float = 0.0010,
    borrow_bps_ann: float = 0.0040,
) -> Dict[str, object]:
    """Dollar-neutral (+0.5 / -0.5) factor simulator with optional PIT mask & hysteresis buffer."""
    sig_tradable = signal.where(pit_mask) if pit_mask is not None else signal
    ranks = sig_tradable.shift(1).rank(axis=1, pct=True).values
    ret_arr = daily_returns.fillna(0.0).values
    T_len, N_len = ranks.shape

    valid_rows = np.where(np.sum(~np.isnan(ranks), axis=1) >= 20)[0]
    start_t = int(valid_rows[0])

    w_hist = np.zeros((T_len, N_len), dtype=float)
    gross_ret = np.full(T_len, np.nan, dtype=float)
    net_ret = np.full(T_len, np.nan, dtype=float)
    turnover = np.full(T_len, np.nan, dtype=float)

    w_curr = np.zeros(N_len, dtype=float)
    in_long = np.zeros(N_len, dtype=bool)
    in_short = np.zeros(N_len, dtype=bool)

    for t in range(start_t, T_len):
        turn_t = 0.0
        if (t - start_t) % rebalance_freq == 0:
            r_row = ranks[t]
            valid = ~np.isnan(r_row)
            new_long = valid & ((r_row >= entry_thresh) | (in_long & (r_row >= exit_thresh)))
            new_short = valid & (
                (r_row <= (1.0 - entry_thresh)) | (in_short & (r_row <= (1.0 - exit_thresh)))
            )
            overlap = new_long & new_short
            new_long &= ~overlap
            new_short &= ~overlap

            w_target = np.zeros(N_len, dtype=float)
            n_l, n_s = int(new_long.sum()), int(new_short.sum())
            if n_l > 0 and n_s > 0:
                w_target[new_long] = 0.5 / n_l
                w_target[new_short] = -0.5 / n_s
                in_long, in_short = new_long, new_short
            else:
                in_long[:] = False
                in_short[:] = False

            turn_t = float(np.abs(w_target - w_curr).sum())
            w_curr = w_target

        w_hist[t] = w_curr
        r_g = float(np.dot(w_curr, ret_arr[t]))
        short_gross = float(np.abs(np.minimum(w_curr, 0.0)).sum())
        r_n = r_g - turn_t * bps_cost - short_gross * (borrow_bps_ann / 252.0)

        gross_ret[t] = r_g
        net_ret[t] = r_n
        turnover[t] = turn_t

        denom = max(1.0 + r_n, 0.1)
        w_curr = w_curr * (1.0 + ret_arr[t]) / denom

    idx = daily_returns.index
    return {
        "weights": w_hist,
        "gross": pd.Series(gross_ret, index=idx),
        "net": pd.Series(net_ret, index=idx),
        "turnover": pd.Series(turnover, index=idx),
    }


def run_turnover_and_pit_diagnostics(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    daily_returns: pd.DataFrame,
    market_returns: pd.Series,
    pit_mask: pd.DataFrame,
    is_range: Tuple[str, str],
    oos_range: Tuple[str, str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Produces (1) buffer turnover diagnostics and (2) unmasked vs PIT-masked bias ablation."""
    # 1. Turnover diagnostic comparing 10d unbuffered vs 21d buffered (0.90/0.75)
    turn_rows = []
    for cfg_name, freq, entry_t, exit_t in [
        ("10d_NoBuffer", 10, 0.90, 0.90),
        ("10d_Buffered_90_75", 10, 0.90, 0.75),
        ("21d_Buffered_90_75", 21, 0.90, 0.75),
    ]:
        sigs = build_raw_signals(close, volume, daily_returns, mom_skip=10, rev_window=freq)
        for name, sig in sigs.items():
            res = simulate_factor_with_buffer(
                sig, daily_returns, pit_mask=None,
                entry_thresh=entry_t, exit_thresh=exit_t, rebalance_freq=freq,
            )
            row = {"Config": cfg_name, "Factor": name}
            for tag, (s, e) in [("IS", is_range), ("OOS", oos_range)]:
                al = pd.concat([res["gross"], res["net"], res["turnover"], market_returns], axis=1).loc[s:e].dropna()
                g, n, t, m = al.iloc[:, 0], al.iloc[:, 1], al.iloc[:, 2], al.iloc[:, 3]
                row[f"{tag} GrossSR"] = (g.mean() * 252) / (g.std() * np.sqrt(252))
                row[f"{tag} NetSR"] = (n.mean() * 252) / (n.std() * np.sqrt(252))
                row[f"{tag} Turn(x)"] = t.mean() * 252
                row[f"{tag} Beta"] = np.cov(n, m)[0, 1] / np.var(m, ddof=1)
            turn_rows.append(row)
    turnover_df = pd.DataFrame(turn_rows).round(2)

    # 2. Pre-inclusion survivorship bias ablation (21d, 0.90/0.75 buffer)
    sigs_21 = build_raw_signals(close, volume, daily_returns, mom_skip=10, rev_window=21)
    ablation_rows = []
    for name, sig in sigs_21.items():
        unmasked = simulate_factor_with_buffer(sig, daily_returns, pit_mask=None, entry_thresh=0.90, exit_thresh=0.75, rebalance_freq=21)
        masked = simulate_factor_with_buffer(sig, daily_returns, pit_mask=pit_mask, entry_thresh=0.90, exit_thresh=0.75, rebalance_freq=21)
        row = {"Factor": name}
        for lbl, res in [("Unmasked", unmasked), ("PIT_Mask", masked)]:
            for tag, (s, e) in [("IS", is_range), ("OOS", oos_range)]:
                n = res["net"].loc[s:e].dropna()
                row[f"{tag}_{lbl}_SR"] = (n.mean() * 252) / (n.std() * np.sqrt(252))
        row["IS_Bias_Drop"] = row["IS_PIT_Mask_SR"] - row["IS_Unmasked_SR"]
        row["OOS_Bias_Drop"] = row["OOS_PIT_Mask_SR"] - row["OOS_Unmasked_SR"]
        ablation_rows.append(row)
    ablation_df = pd.DataFrame(ablation_rows).set_index("Factor").round(2)

    return turnover_df, ablation_df


# ==========================================
# 3. Walk-Forward Multi-Factor Engine (SLSQP vs EW)
# ==========================================
def _optimize_factor_weights(
    window_returns: np.ndarray,
    prev_weights: np.ndarray,
    l2_reg: float = 1.0,
    tc_reg: float = 0.5,
    max_factor_weight: float = 0.50,
) -> np.ndarray:
    K = window_returns.shape[1]
    w_eq = np.ones(K) / K
    mu = window_returns.mean(axis=0) * 252.0
    sigma = LedoitWolf().fit(window_returns).covariance_ * 252.0 + 1e-6 * np.eye(K)

    def objective(w: np.ndarray) -> float:
        port_ret = float(np.dot(w, mu))
        port_vol = float(np.sqrt(np.dot(w, np.dot(sigma, w))))
        return (
            -port_ret / (port_vol + 1e-8)
            + l2_reg * float(np.sum((w - w_eq) ** 2))
            + tc_reg * float(np.sum((w - prev_weights) ** 2))
        )

    res = minimize(
        objective,
        x0=prev_weights,
        method="SLSQP",
        bounds=[(0.0, max_factor_weight) for _ in range(K)],
        constraints=({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},),
    )
    if res.success and np.all(np.isfinite(res.x)):
        w_opt = np.clip(res.x, 0.0, max_factor_weight)
        return w_opt / np.sum(w_opt)
    return prev_weights.copy()


def run_walk_forward_backtest(
    holdings_dict: Dict[str, np.ndarray],
    factor_returns: pd.DataFrame,
    daily_returns: pd.DataFrame,
    lookback: int = 252,
    rebalance_freq: int = 21,
    vol_window: int = 60,
    target_ann_vol: float = 0.15,
    bps_cost: float = 0.0010,
    borrow_bps_ann: float = 0.0040,
    l2_reg: float = 1.0,
    tc_reg: float = 0.5,
    max_factor_weight: float = 0.50,
    max_gross_leverage: float = 2.0,
    allocation_mode: str = "slsqp",
) -> Dict[str, object]:
    """Strictly causal walk-forward portfolio backtest with stock-level turnover & borrow costs."""
    factor_names = list(factor_returns.columns)
    K = len(factor_names)
    dates = factor_returns.index
    T_len, N_len = daily_returns.shape

    rolling_vol = factor_returns.rolling(vol_window, min_periods=20).std().shift(1) * np.sqrt(252.0)
    vol_scalars = (target_ann_vol / rolling_vol.replace(0.0, np.nan)).clip(0.25, 3.0).ffill()
    scaled_factor_returns = factor_returns * vol_scalars

    valid_rows = np.where(scaled_factor_returns.notna().all(axis=1))[0]
    start_t = int(valid_rows[0] + lookback)

    holdings_3d = np.stack([holdings_dict[nm] for nm in factor_names], axis=0)
    vol_scalars_arr = vol_scalars.values
    scaled_ret_arr = scaled_factor_returns.values
    returns_arr = daily_returns.fillna(0.0).values

    gross_returns = np.zeros(T_len - start_t)
    net_returns = np.zeros(T_len - start_t)
    daily_turnover = np.zeros(T_len - start_t)
    daily_gross_lev = np.zeros(T_len - start_t)
    hist_fac_weights = np.zeros((T_len - start_t, K))

    w_stock_curr = np.zeros(N_len)
    w_fac_curr = np.ones(K) / K

    for idx, t in enumerate(range(start_t, T_len)):
        turn_t = 0.0
        if idx % rebalance_freq == 0:
            if allocation_mode == "slsqp":
                w_fac_curr = _optimize_factor_weights(
                    scaled_ret_arr[t - lookback : t],
                    prev_weights=w_fac_curr,
                    l2_reg=l2_reg,
                    tc_reg=tc_reg,
                    max_factor_weight=max_factor_weight,
                )
            elif allocation_mode == "equal_weight":
                w_fac_curr = np.ones(K) / K
            else:
                raise ValueError(f"Unknown allocation_mode: {allocation_mode}")

            w_target = np.zeros(N_len)
            for k in range(K):
                w_target += w_fac_curr[k] * vol_scalars_arr[t, k] * holdings_3d[k, t]

            gross_exp = float(np.abs(w_target).sum())
            if gross_exp > max_gross_leverage:
                w_target *= max_gross_leverage / gross_exp

            turn_t = float(np.abs(w_target - w_stock_curr).sum())
            w_stock_curr = w_target

        r_gross = float(np.dot(w_stock_curr, returns_arr[t]))
        short_gross = float(np.abs(np.minimum(w_stock_curr, 0.0)).sum())
        r_net = r_gross - turn_t * bps_cost - short_gross * (borrow_bps_ann / 252.0)

        gross_returns[idx] = r_gross
        net_returns[idx] = r_net
        daily_turnover[idx] = turn_t
        daily_gross_lev[idx] = float(np.abs(w_stock_curr).sum())
        hist_fac_weights[idx] = w_fac_curr

        denom = max(1.0 + r_net, 0.1)
        w_stock_curr = w_stock_curr * (1.0 + returns_arr[t]) / denom

    out_idx = dates[start_t:]
    return {
        "gross_returns": pd.Series(gross_returns, index=out_idx),
        "net_returns": pd.Series(net_returns, index=out_idx),
        "turnover": pd.Series(daily_turnover, index=out_idx),
        "gross_leverage": pd.Series(daily_gross_lev, index=out_idx),
        "factor_weights": pd.DataFrame(hist_fac_weights, index=out_idx, columns=factor_names),
    }


def compute_metrics(
    returns: pd.Series,
    market_returns: pd.Series,
    rf_rate: float = 0.02,
    is_long_short: bool = True,
    turnover: pd.Series | None = None,
    gross_leverage: pd.Series | None = None,
) -> Dict[str, float]:
    aligned = pd.concat([returns, market_returns], axis=1).dropna()
    r, m = aligned.iloc[:, 0], aligned.iloc[:, 1]

    cum = (1.0 + r).cumprod()
    tot_ret = float(cum.iloc[-1] - 1.0)
    cagr = float((1.0 + tot_ret) ** (252.0 / len(r)) - 1.0)
    ann_vol = float(r.std() * np.sqrt(252.0))

    rf_daily = rf_rate / 252.0
    r_ex = r if is_long_short else (r - rf_daily)
    m_ex = m - rf_daily
    sharpe = float((r_ex.mean() * 252.0) / ann_vol) if ann_vol > 0 else 0.0
    max_dd = float((cum / cum.cummax() - 1.0).min())

    var_m = float(np.var(m_ex, ddof=1))
    beta = float(np.cov(r_ex, m_ex)[0, 1] / var_m) if var_m > 0 else 0.0
    ann_alpha = float((r_ex.mean() - beta * m_ex.mean()) * 252.0)

    out = {
        "Total Ret%": tot_ret * 100,
        "CAGR%": cagr * 100,
        "Ann Vol%": ann_vol * 100,
        "Excess SR": sharpe,
        "Max DD%": max_dd * 100,
        "Beta": beta,
        "Ann Alpha%": ann_alpha * 100,
    }
    if turnover is not None:
        out["Turn(x)"] = float(turnover.reindex(r.index).mean() * 252.0)
    if gross_leverage is not None:
        out["Gross Lev"] = float(gross_leverage.reindex(r.index).mean())
    return out


def print_summary_table(
    label: str,
    slsqp_bt: dict,
    ew_bt: dict,
    market_returns: pd.Series,
    start_date: str,
    end_date: str,
    rf_rate: float,
) -> pd.DataFrame:
    s_g = slsqp_bt["gross_returns"].loc[start_date:end_date]
    s_n = slsqp_bt["net_returns"].loc[start_date:end_date]
    e_n = ew_bt["net_returns"].loc[start_date:end_date]
    mkt = market_returns.reindex(s_n.index).fillna(0.0)

    rows = {
        "SLSQP (Gross)": compute_metrics(s_g, mkt, rf_rate=rf_rate, is_long_short=True, turnover=slsqp_bt["turnover"], gross_leverage=slsqp_bt["gross_leverage"]),
        "SLSQP (Net)": compute_metrics(s_n, mkt, rf_rate=rf_rate, is_long_short=True, turnover=slsqp_bt["turnover"], gross_leverage=slsqp_bt["gross_leverage"]),
        "Equal-Weight (Net)": compute_metrics(e_n, mkt, rf_rate=rf_rate, is_long_short=True, turnover=ew_bt["turnover"], gross_leverage=ew_bt["gross_leverage"]),
        "SPY Benchmark": compute_metrics(mkt, mkt, rf_rate=rf_rate, is_long_short=False),
    }
    summary_df = pd.DataFrame(rows).T.round(2)
    print(f"\n{'=' * 100}")
    print(f"  {label} ({s_n.index[0].date()} to {s_n.index[-1].date()})")
    print(f"{'=' * 100}")
    print(summary_df.to_string())
    return summary_df


def plot_diagnostics(
    slsqp_bt: dict,
    ew_bt: dict,
    market_returns: pd.Series,
    oos_split_date: str,
    save_path: Path,
    show: bool = False,
) -> None:
    s_g = slsqp_bt["gross_returns"]
    s_n = slsqp_bt["net_returns"]
    e_n = ew_bt["net_returns"]
    mkt = market_returns.reindex(s_n.index).fillna(0.0)
    split_ts = pd.Timestamp(oos_split_date)

    fig, axes = plt.subplots(3, 1, figsize=(12, 13))

    (1 + s_g.loc[oos_split_date:]).cumprod().plot(ax=axes[0], label="Dynamic SLSQP (Gross)", linestyle="--", alpha=0.7)
    (1 + s_n.loc[oos_split_date:]).cumprod().plot(ax=axes[0], label="Dynamic SLSQP (Net)", linewidth=2.0)
    (1 + e_n.loc[oos_split_date:]).cumprod().plot(ax=axes[0], label="Equal-Weight (Net)", linewidth=1.8)
    (1 + mkt.loc[oos_split_date:]).cumprod().plot(ax=axes[0], label="SPY Benchmark", alpha=0.75)
    axes[0].set_title("S&P 500 PIT-Masked Out-of-Sample Growth of $1 (After Stock-Level Turnover & Borrow)")
    axes[0].set_ylabel("Portfolio Value ($)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    for lbl, ser in [("Dynamic SLSQP (Net)", s_n), ("Equal-Weight (Net)", e_n)]:
        c = (1 + ser).cumprod()
        (c / c.cummax() - 1.0).plot(ax=axes[1], label=lbl)
    axes[1].axvline(split_ts, color="red", linestyle="--", label="IS / OOS Split")
    axes[1].set_title("Full-Sample Underwater Drawdown Curve (2017-2026)")
    axes[1].set_ylabel("Drawdown")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    slsqp_bt["factor_weights"].plot(ax=axes[2], linewidth=1.5)
    axes[2].axvline(split_ts, color="red", linestyle="--", label="IS / OOS Split")
    axes[2].set_title("Stabilized Walk-Forward Factor Allocations (Ledoit-Wolf + L2 Shrinkage)")
    axes[2].set_ylabel("Factor Weight")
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Run S&P 500 multi-factor backtest & bias audit.")
    parser.add_argument("--show", action="store_true", help="Display matplotlib windows interactively.")
    args = parser.parse_args()

    IS_EVAL_START = "2017-03-01"
    IS_END_DATE = "2023-12-31"
    OOS_START_DATE = "2024-01-01"
    BPS_COST = 0.0010
    BORROW_BPS_ANN = 0.0040

    out_dir = PROJECT_ROOT / "outputs"
    fig_dir = PROJECT_ROOT / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    close, volume, daily_returns, market_returns = load_sp500_data()
    meta_df = get_sp500_metadata()
    pit_mask = build_pit_entry_mask(close.index, close.columns, meta_df)

    active_counts = (pit_mask & close.notna()).sum(axis=1)
    active_by_year = active_counts.groupby(active_counts.index.year).last()
    print("Tradable S&P 500 constituents by year-end (after PIT entry mask):")
    print(active_by_year.to_string())

    # Stage 1 & 2: Turnover buffer & PIT pre-inclusion bias ablation
    oos_end_str = str(close.index[-1].date())
    turnover_df, ablation_df = run_turnover_and_pit_diagnostics(
        close, volume, daily_returns, market_returns, pit_mask,
        is_range=(IS_EVAL_START, IS_END_DATE),
        oos_range=(OOS_START_DATE, oos_end_str),
    )
    print("\n=== TURNOVER & RANK HYSTERESIS BUFFER DIAGNOSTIC ===")
    print(turnover_df.to_string(index=False))
    print("\n=== PRE-INCLUSION SURVIVORSHIP BIAS ABLATION (21d, 0.90/0.75 Buffer) ===")
    print(ablation_df.to_string())

    # Stage 3: Strictly In-Sample Grid Search on PIT-masked, buffered factors
    close_is, vol_is, ret_is, mask_is = (
        close.loc[:IS_END_DATE], volume.loc[:IS_END_DATE],
        daily_returns.loc[:IS_END_DATE], pit_mask.loc[:IS_END_DATE],
    )
    param_grid = {
        "entry_thresh": [0.85, 0.90],
        "mom_skip": [10, 21],
        "rebalance_freq": [21],
        "lookback": [126, 252],
        "l2_reg": [0.5, 2.0],
    }
    grid_rows = []
    for entry_t, m_skip, freq in itertools.product(
        param_grid["entry_thresh"], param_grid["mom_skip"], param_grid["rebalance_freq"]
    ):
        exit_t = round(entry_t - 0.15, 2)
        sigs_is = build_raw_signals(close_is, vol_is, ret_is, mom_skip=m_skip, rev_window=freq)
        h_is, r_is = {}, {}
        for nm, sig in sigs_is.items():
            sim = simulate_factor_with_buffer(
                sig, ret_is, pit_mask=mask_is,
                entry_thresh=entry_t, exit_thresh=exit_t, rebalance_freq=freq,
            )
            h_is[nm] = sim["weights"]
            r_is[nm] = sim["gross"]
        f_ret_is = pd.DataFrame(r_is, index=ret_is.index)

        for lb, l2 in itertools.product(param_grid["lookback"], param_grid["l2_reg"]):
            bt = run_walk_forward_backtest(
                h_is, f_ret_is, ret_is,
                lookback=lb, rebalance_freq=freq,
                bps_cost=BPS_COST, borrow_bps_ann=BORROW_BPS_ANN,
                l2_reg=l2, allocation_mode="slsqp",
            )
            net_r = bt["net_returns"].loc[IS_EVAL_START:]
            vol = net_r.std() * np.sqrt(252.0)
            grid_rows.append({
                "entry_thresh": entry_t,
                "exit_thresh": exit_t,
                "mom_skip": m_skip,
                "rebalance_freq": freq,
                "lookback": lb,
                "l2_reg": l2,
                "is_net_sharpe": (net_r.mean() * 252.0) / vol if vol > 0 else 0.0,
                "is_ann_turnover": bt["turnover"].loc[IS_EVAL_START:].mean() * 252.0,
            })

    grid_df = pd.DataFrame(grid_rows).sort_values("is_net_sharpe", ascending=False).reset_index(drop=True)
    print("\nTop 5 In-Sample PIT-Masked Parameter Sets:")
    print(grid_df.head(5).round(3).to_string(index=False))

    # Full causal backtest with winning IS parameters
    best = grid_df.iloc[0]
    sigs_full = build_raw_signals(
        close, volume, daily_returns,
        mom_skip=int(best["mom_skip"]), rev_window=int(best["rebalance_freq"]),
    )
    h_full, r_full = {}, {}
    for nm, sig in sigs_full.items():
        sim = simulate_factor_with_buffer(
            sig, daily_returns, pit_mask=pit_mask,
            entry_thresh=float(best["entry_thresh"]),
            exit_thresh=float(best["exit_thresh"]),
            rebalance_freq=int(best["rebalance_freq"]),
        )
        h_full[nm] = sim["weights"]
        r_full[nm] = sim["gross"]
    f_ret_full = pd.DataFrame(r_full, index=daily_returns.index)

    slsqp_bt = run_walk_forward_backtest(
        h_full, f_ret_full, daily_returns,
        lookback=int(best["lookback"]), rebalance_freq=int(best["rebalance_freq"]),
        bps_cost=BPS_COST, borrow_bps_ann=BORROW_BPS_ANN,
        l2_reg=float(best["l2_reg"]), allocation_mode="slsqp",
    )
    ew_bt = run_walk_forward_backtest(
        h_full, f_ret_full, daily_returns,
        lookback=int(best["lookback"]), rebalance_freq=int(best["rebalance_freq"]),
        bps_cost=BPS_COST, borrow_bps_ann=BORROW_BPS_ANN,
        allocation_mode="equal_weight",
    )

    is_summary_df = print_summary_table(
        "IN-SAMPLE PERFORMANCE (PIT-MASKED, USED FOR TUNING)",
        slsqp_bt, ew_bt, market_returns, IS_EVAL_START, IS_END_DATE, rf_rate=0.02,
    )
    oos_summary_df = print_summary_table(
        "LOCKED OUT-OF-SAMPLE PERFORMANCE (PIT-MASKED TEST SET)",
        slsqp_bt, ew_bt, market_returns, OOS_START_DATE, oos_end_str, rf_rate=0.045,
    )

    # Export all audit tables & diagnostics
    turnover_df.to_csv(out_dir / "sp500_turnover_diagnostic.csv", index=False)
    ablation_df.to_csv(out_dir / "sp500_pit_ablation.csv", index_label="Factor")
    grid_df.round(3).to_csv(out_dir / "sp500_grid_search.csv", index=False)
    is_summary_df.to_csv(out_dir / "sp500_is_summary.csv", index_label="Strategy")
    oos_summary_df.to_csv(out_dir / "sp500_oos_summary.csv", index_label="Strategy")
    print(f"\nSaved S&P 500 audit CSVs to: {out_dir}")

    plot_diagnostics(
        slsqp_bt, ew_bt, market_returns,
        oos_split_date=OOS_START_DATE,
        save_path=fig_dir / "sp500_drawdown_weights.png",
        show=args.show,
    )


if __name__ == "__main__":
    main()
