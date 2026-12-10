"""Download and cache survivorship-audited S&P 500 and 38-ETF multi-asset datasets.

Run from the repository root:
    python src/01_download_data.py
    python src/01_download_data.py --sp500-only
    python src/01_download_data.py --etf-only
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

ETF_UNIVERSE: dict[str, list[str]] = {
    "US_Sectors": ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY", "VOX", "VNQ"],
    "US_Style": ["QQQ", "IWM", "IJH", "IWD"],
    "Intl_Equity": ["EWJ", "EWG", "EWU", "EWC", "EWA", "FXI", "EWZ", "EWY", "EWT", "INDA"],
    "Fixed_Income": ["SHY", "IEF", "TLT", "TIP", "LQD", "HYG", "EMB"],
    "Commodities_FX": ["GLD", "SLV", "DBC", "DBA", "DBB", "UUP"],
}
ALL_ETF_TICKERS: list[str] = [t for group in ETF_UNIVERSE.values() for t in group]

WIKI_SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    )
}


def download_sp500_dataset(
    start_dt: dt.date = dt.date(2015, 1, 1),
    end_dt: dt.date = dt.date(2026, 12, 1),
    out_dir: Path = DATA_DIR,
) -> None:
    """Scrapes current S&P 500 metadata from Wikipedia and downloads daily OHLCV."""
    print(f"[S&P 500] Fetching constituent metadata from {WIKI_SP500_URL}...")
    resp = requests.get(WIKI_SP500_URL, headers=HTTP_HEADERS, timeout=20)
    resp.raise_for_status()

    tables = pd.read_html(io.StringIO(resp.text), attrs={"id": "constituents"})
    meta_df = tables[0]
    meta_path = out_dir / "sp500_companies.csv"
    meta_df.to_csv(meta_path, index=False)

    tickers = [
        str(sym).strip().replace(".", "-")
        for sym in meta_df["Symbol"].dropna().tolist()
    ]
    print(f"[S&P 500] Saved {len(tickers)} constituent records to {meta_path}")

    print(f"[S&P 500] Downloading {len(tickers)} equities + SPY ({start_dt} to {end_dt})...")
    spy_data = yf.download(
        "SPY", start=start_dt, end=end_dt, interval="1d", auto_adjust=True, progress=False
    )
    sp500_data = yf.download(
        tickers, start=start_dt, end=end_dt, interval="1d", auto_adjust=True, progress=True
    )

    spy_path = out_dir / "SPY_data_d.pk"
    sp500_path = out_dir / "SP500_data_d.pk"
    spy_data.to_pickle(spy_path)
    sp500_data.to_pickle(sp500_path)

    close = sp500_data["Close"]
    print(
        f"[S&P 500] Saved {sp500_path.name} ({close.shape[0]} days x {close.shape[1]} tickers; "
        f"{close.index.min().date()} to {close.index.max().date()})"
    )


def download_etf_dataset(
    start_dt: dt.date = dt.date(2013, 1, 1),
    end_dt: dt.date = dt.date(2026, 12, 1),
    out_dir: Path = DATA_DIR,
) -> None:
    """Downloads survivorship-free 38-ETF panel, SPY benchmark, and ^IRX T-bill yields."""
    print(f"[ETF] Downloading {len(ALL_ETF_TICKERS)} ETFs + SPY + ^IRX ({start_dt} to {end_dt})...")
    etf_raw = yf.download(
        ALL_ETF_TICKERS, start=start_dt, end=end_dt, interval="1d", auto_adjust=False, progress=True
    )
    spy_raw = yf.download(
        "SPY", start=start_dt, end=end_dt, interval="1d", auto_adjust=False, progress=False
    )
    irx_raw = yf.download(
        "^IRX", start=start_dt, end=end_dt, interval="1d", auto_adjust=False, progress=False
    )

    adj_close = etf_raw["Adj Close"]
    raw_close = etf_raw["Close"]
    missing_pct = adj_close.isna().mean().sort_values(ascending=False)

    print(
        f"[ETF] Downloaded {adj_close.shape[0]} days x {adj_close.shape[1]} ETFs "
        f"({adj_close.index.min().date()} to {adj_close.index.max().date()})"
    )
    print("[ETF] Top 5 missing-value percentages (should be near 0.0%):")
    print((missing_pct.head(5) * 100).round(2).to_string())

    if "TLT" in adj_close.columns and "TLT" in raw_close.columns:
        tlt_yield = (
            (adj_close["TLT"] / adj_close["TLT"].shift(252))
            / (raw_close["TLT"] / raw_close["TLT"].shift(252))
            - 1.0
        ).dropna()
        print(f"[ETF] Integrity check — TLT implied trailing 12m yield (median): {tlt_yield.median() * 100:.2f}%")

    etf_raw.to_pickle(out_dir / "ETF_data_d.pk")
    spy_raw.to_pickle(out_dir / "SPY_etf_bench.pk")
    irx_raw.to_pickle(out_dir / "IRX_rate_d.pk")
    print(f"[ETF] Saved ETF_data_d.pk, SPY_etf_bench.pk, and IRX_rate_d.pk to {out_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download market datasets for the backtest audit.")
    parser.add_argument("--sp500-only", action="store_true", help="Download only S&P 500 equity data.")
    parser.add_argument("--etf-only", action="store_true", help="Download only 38-ETF multi-asset data.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if args.sp500_only and not args.etf_only:
        download_sp500_dataset()
    elif args.etf_only and not args.sp500_only:
        download_etf_dataset()
    else:
        download_sp500_dataset()
        print()
        download_etf_dataset()


if __name__ == "__main__":
    main()
