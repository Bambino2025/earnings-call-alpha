"""Stock and benchmark price data fetching for earnings event backtesting."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Optional

import pandas as pd
import yfinance as yf
from rich.console import Console

from src.models.schemas import PriceWindow

console = Console()

# Horizons in trading days relative to the earnings event
_HORIZONS = (1, 2, 5, 10, 21)


def _extract_close(df: pd.DataFrame) -> pd.Series:
    """Extract the Close price series, handling yfinance multi-level columns.

    yfinance sometimes returns a MultiIndex on columns (e.g. ('Close', 'AAPL'))
    depending on version and whether multiple tickers were requested. This helper
    normalises both cases into a flat Series.
    """
    if df.empty:
        return pd.Series(dtype=float)

    if isinstance(df.columns, pd.MultiIndex):
        # Multi-level: pick the 'Close' top-level, then flatten
        if "Close" in df.columns.get_level_values(0):
            close = df["Close"]
            # If still a DataFrame (multiple tickers), take the first column
            if isinstance(close, pd.DataFrame):
                close = close.iloc[:, 0]
            return close
    elif "Close" in df.columns:
        return df["Close"]

    raise ValueError(f"Cannot find Close column in DataFrame with columns: {list(df.columns)}")


def _find_trading_day_price(
    close: pd.Series,
    event_date: date,
    offset: int,
) -> Optional[float]:
    """Find the closing price at a given trading-day offset from event_date.

    Args:
        close: Series of closing prices indexed by datetime.
        event_date: The reference date (earnings call / filing date).
        offset: Trading day offset. -1 = one trading day before, +5 = five after.

    Returns:
        The closing price, or None if the data doesn't cover that date.
    """
    idx = close.index.normalize()
    target = pd.Timestamp(event_date)

    # Find the position of event_date (or nearest trading day at/after it)
    valid_dates = idx[idx >= target] if offset >= 0 else idx[idx <= target]
    if valid_dates.empty:
        return None

    if offset >= 0:
        anchor_pos = close.index.get_loc(valid_dates[0])
    else:
        anchor_pos = close.index.get_loc(valid_dates[-1])

    target_pos = anchor_pos + offset
    if target_pos < 0 or target_pos >= len(close):
        return None

    price = close.iloc[target_pos]
    if pd.isna(price):
        return None
    return float(price)


def _download_prices(ticker: str, start: date, end: date) -> pd.Series:
    """Download closing prices for a single ticker via yfinance."""
    df = yf.download(
        ticker,
        start=start.isoformat(),
        end=end.isoformat(),
        progress=False,
        auto_adjust=True,
    )
    if df.empty:
        console.log(f"[yellow]No price data for {ticker} ({start} to {end})[/]")
        return pd.Series(dtype=float)
    return _extract_close(df)


def get_price_window(
    ticker: str,
    event_date: date,
    benchmark: str = "SPY",
) -> Optional[PriceWindow]:
    """Fetch stock and benchmark prices around an earnings event.

    Downloads a wide date range (10 trading days before to 45 calendar days
    after) and extracts closing prices at T-1, T+1, T+2, T+5, T+10, T+21
    for both the stock and benchmark.

    Args:
        ticker: Stock ticker symbol.
        event_date: Date of the earnings call / filing.
        benchmark: Benchmark ticker for excess return calculation.

    Returns:
        A PriceWindow object, or None if critical prices are unavailable.
    """
    # Pad generously: 20 calendar days back covers 10+ trading days,
    # 45 calendar days forward covers 21+ trading days
    start = event_date - timedelta(days=20)
    end = event_date + timedelta(days=45)

    console.log(f"[blue]Fetching prices for {ticker} + {benchmark} around {event_date}[/]")

    stock_close = _download_prices(ticker, start, end)
    bench_close = _download_prices(benchmark, start, end)

    if stock_close.empty or bench_close.empty:
        return None

    # T-1 is required — without it we can't compute any returns
    price_t_minus_1 = _find_trading_day_price(stock_close, event_date, -1)
    bench_t_minus_1 = _find_trading_day_price(bench_close, event_date, -1)

    if price_t_minus_1 is None or bench_t_minus_1 is None:
        console.log(f"[yellow]Missing T-1 price for {ticker} on {event_date}, skipping[/]")
        return None

    # Build horizon prices
    stock_horizons = {
        h: _find_trading_day_price(stock_close, event_date, h) for h in _HORIZONS
    }
    bench_horizons = {
        h: _find_trading_day_price(bench_close, event_date, h) for h in _HORIZONS
    }

    return PriceWindow(
        ticker=ticker.upper(),
        event_date=event_date,
        benchmark_ticker=benchmark,
        price_t_minus_1=price_t_minus_1,
        price_t_plus_1=stock_horizons[1],
        price_t_plus_2=stock_horizons[2],
        price_t_plus_5=stock_horizons[5],
        price_t_plus_10=stock_horizons[10],
        price_t_plus_21=stock_horizons[21],
        bench_t_minus_1=bench_t_minus_1,
        bench_t_plus_1=bench_horizons[1],
        bench_t_plus_2=bench_horizons[2],
        bench_t_plus_5=bench_horizons[5],
        bench_t_plus_10=bench_horizons[10],
        bench_t_plus_21=bench_horizons[21],
    )


def get_price_windows_batch(
    events: list[tuple[str, date]],
    benchmark: str = "SPY",
) -> dict[tuple[str, date], PriceWindow]:
    """Fetch price windows for multiple (ticker, date) pairs.

    Skips events where price data is unavailable. Logs progress via rich.

    Args:
        events: List of (ticker, event_date) tuples.
        benchmark: Benchmark ticker for excess returns.

    Returns:
        Dictionary mapping (ticker, event_date) to PriceWindow for successful fetches.
    """
    results: dict[tuple[str, date], PriceWindow] = {}
    total = len(events)

    console.rule(f"[bold]Fetching price windows: {total} events")

    for i, (ticker, event_date) in enumerate(events, 1):
        console.log(f"({i}/{total}) {ticker} @ {event_date}")
        window = get_price_window(ticker, event_date, benchmark)
        if window is not None:
            results[(ticker, event_date)] = window
        else:
            console.log(f"  [yellow]Skipped — insufficient price data[/]")

    console.log(f"[bold green]Fetched {len(results)}/{total} price windows[/]")
    return results
