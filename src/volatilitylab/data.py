"""Synthetic volatility process and optional Yahoo Finance return ingestion."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def simulate_garch_returns(days: int = 2500, seed: int = 42,
                           omega: float = 2e-6, alpha: float = 0.08,
                           beta: float = 0.90) -> pd.Series:
    """Simulate decimal returns from a Gaussian GARCH(1,1) process."""
    if days < 100:
        raise ValueError("days must be at least 100")
    if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 1:
        raise ValueError("require omega>0, alpha>=0, beta>=0 and alpha+beta<1")
    rng = np.random.default_rng(seed)
    variance = np.empty(days)
    returns = np.empty(days)
    unconditional = omega / (1 - alpha - beta)
    variance[0] = unconditional
    for i in range(days):
        returns[i] = np.sqrt(variance[i]) * rng.normal()
        if i + 1 < days:
            variance[i + 1] = omega + alpha * returns[i] ** 2 + beta * variance[i]
    index = pd.bdate_range("2015-01-01", periods=days)
    return pd.Series(returns, index=index, name="return")


def fetch_yahoo_returns(ticker: str = "SPY", period: str = "10y") -> pd.Series:
    """Download adjusted close prices with yfinance; network is required."""
    try:
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError("Install yfinance to download market data") from exc
    frame = yf.download(ticker, period=period, auto_adjust=True, progress=False)
    if frame.empty or "Close" not in frame:
        raise ValueError(f"No adjusted close history returned for {ticker}")
    close = frame["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    returns = close.pct_change().dropna().astype(float)
    returns.name = "return"
    return returns


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/synthetic_returns.csv"))
    parser.add_argument("--days", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ticker")
    parser.add_argument("--period", default="10y")
    args = parser.parse_args()
    series = fetch_yahoo_returns(args.ticker, args.period) if args.ticker else simulate_garch_returns(args.days, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    series.to_frame().to_csv(args.output, index_label="date")
    print(f"Saved {len(series):,} returns to {args.output}")


if __name__ == "__main__":
    main()
