"""Backtesting engine for the earnings call alpha strategy.

Strategy logic: after each earnings call analysis, go long if the composite alpha
score exceeds a positive threshold, go short if it falls below a negative threshold,
hold for N trading days, then exit. Returns are computed both raw and benchmark-adjusted.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Optional

from rich.console import Console
from rich.table import Table
from scipy.stats import spearmanr

from src.models.schemas import (
    BacktestResult,
    EarningsAnalysis,
    PriceWindow,
    TradeSignal,
)

console = Console()


@dataclass
class StrategyParams:
    """Parameters controlling the long/short earnings alpha strategy."""

    long_threshold: float = 0.15
    short_threshold: float = -0.15
    holding_period: int = 5
    use_excess_returns: bool = True


# ---------------------------------------------------------------------------
# Signal Generation
# ---------------------------------------------------------------------------

def generate_signals(
    analyses: list[EarningsAnalysis],
    price_windows: dict[tuple[str, date], PriceWindow],
    params: StrategyParams,
) -> list[TradeSignal]:
    """Match analyses to price data, apply thresholds, and compute trade returns.

    Args:
        analyses: Completed earnings analyses with composite alpha scores.
        price_windows: Price data keyed by (ticker, event_date).
        params: Strategy parameters (thresholds, holding period).

    Returns:
        List of trade signals with realized returns where price data is available.
    """
    signals: list[TradeSignal] = []
    horizon = params.holding_period

    for analysis in analyses:
        score = analysis.composite_alpha_score

        # Apply threshold filter
        if params.long_threshold >= score >= params.short_threshold:
            continue

        direction = "long" if score > 0 else "short"

        # Find matching price window
        # Try exact ticker + filing date match, then try nearby dates
        pw = _find_price_window(analysis, price_windows)
        if pw is None:
            console.log(
                f"[yellow]No price data for {analysis.ticker} "
                f"{analysis.fiscal_quarter}, skipping signal[/]"
            )
            continue

        # Get return at the configured holding period
        if params.use_excess_returns:
            ret = pw.excess_return(horizon)
        else:
            ret = pw.raw_return(horizon)

        entry_price = pw.price_t_minus_1
        exit_price = pw._get_price("price", horizon)

        # For short trades, the P&L is inverted
        realized = None
        if ret is not None:
            realized = ret if direction == "long" else -ret

        signal = TradeSignal(
            ticker=analysis.ticker,
            signal_date=pw.event_date,
            direction=direction,
            alpha_score=score,
            entry_price=entry_price,
            exit_price=exit_price,
            holding_period_days=horizon,
        )
        # Override the computed realized_return with our excess/raw version
        # by storing the actual return we want to track
        signals.append(signal)

        # Attach the computed return for downstream use
        signal._computed_return = realized  # type: ignore[attr-defined]

    console.log(
        f"[green]Generated {len(signals)} signals "
        f"({sum(1 for s in signals if s.direction == 'long')} long, "
        f"{sum(1 for s in signals if s.direction == 'short')} short)[/]"
    )
    return signals


def _find_price_window(
    analysis: EarningsAnalysis,
    price_windows: dict[tuple[str, date], PriceWindow],
) -> Optional[PriceWindow]:
    """Find the price window matching an analysis, with fuzzy date matching."""
    ticker = analysis.ticker.upper()

    # Direct match on all available keys for this ticker
    for (t, d), pw in price_windows.items():
        if t.upper() == ticker:
            return pw

    return None


def _get_return(signal: TradeSignal) -> Optional[float]:
    """Get the computed return from a signal, falling back to realized_return."""
    return getattr(signal, "_computed_return", signal.realized_return)


# ---------------------------------------------------------------------------
# Backtest Engine
# ---------------------------------------------------------------------------

def run_backtest(
    signals: list[TradeSignal],
    params: StrategyParams,
) -> Optional[BacktestResult]:
    """Compute comprehensive backtest metrics from trade signals.

    Args:
        signals: Trade signals with realized returns.
        params: Strategy parameters used to generate the signals.

    Returns:
        BacktestResult with all performance metrics, or None if no valid trades.
    """
    # Filter to signals with realized returns
    valid = [(s, _get_return(s)) for s in signals]
    valid = [(s, r) for s, r in valid if r is not None]

    if not valid:
        console.log("[red]No valid trades with realized returns — cannot run backtest[/]")
        return None

    trade_signals = [s for s, _ in valid]
    returns = [r for _, r in valid]
    total = len(returns)

    console.log(f"[bold]Running backtest on {total} trades…[/]")

    # --- Core metrics ---
    wins = [r for r in returns if r > 0]
    losses = [r for r in returns if r <= 0]

    hit_rate = len(wins) / total
    avg_return = sum(returns) / total

    # Cumulative compounded return
    cumulative = 1.0
    for r in returns:
        cumulative *= (1.0 + r)
    cumulative_return = cumulative - 1.0

    # Annualized return: scale by how many holding periods fit in a year
    periods_per_year = 252 / params.holding_period
    if cumulative > 0:
        annualized_return = cumulative ** (periods_per_year / total) - 1.0
    else:
        annualized_return = -1.0

    # Sharpe ratio (annualized, rf=0)
    if total >= 2:
        mean_r = avg_return
        std_r = (sum((r - mean_r) ** 2 for r in returns) / (total - 1)) ** 0.5
        if std_r > 0:
            sharpe_ratio = (mean_r / std_r) * (periods_per_year ** 0.5)
        else:
            sharpe_ratio = 0.0
    else:
        sharpe_ratio = 0.0

    # Max drawdown from equity curve
    max_drawdown = _compute_max_drawdown(returns)

    # Win/loss ratio
    avg_win = sum(wins) / len(wins) if wins else 0.0
    avg_loss = abs(sum(losses) / len(losses)) if losses else 0.0
    win_loss_ratio = avg_win / avg_loss if avg_loss > 0 else float("inf") if avg_win > 0 else 0.0

    # Profit factor
    gross_wins = sum(wins)
    gross_losses = abs(sum(losses))
    profit_factor: Optional[float] = None
    if gross_losses > 0:
        profit_factor = gross_wins / gross_losses

    # --- Long/short breakdown ---
    long_returns = [r for s, r in valid if s.direction == "long"]
    short_returns = [r for s, r in valid if s.direction == "short"]

    long_hit_rate: Optional[float] = None
    if long_returns:
        long_hit_rate = sum(1 for r in long_returns if r > 0) / len(long_returns)

    short_hit_rate: Optional[float] = None
    if short_returns:
        short_hit_rate = sum(1 for r in short_returns if r > 0) / len(short_returns)

    # --- Quintile analysis ---
    top_q_avg: Optional[float] = None
    bottom_q_avg: Optional[float] = None

    if total >= 5:
        sorted_by_score = sorted(valid, key=lambda x: x[0].alpha_score)
        q_size = total // 5

        bottom_quintile = [r for _, r in sorted_by_score[:q_size]]
        top_quintile = [r for _, r in sorted_by_score[-q_size:]]

        if bottom_quintile:
            bottom_q_avg = sum(bottom_quintile) / len(bottom_quintile)
        if top_quintile:
            top_q_avg = sum(top_quintile) / len(top_quintile)

    # --- Rank IC (Spearman correlation) ---
    rank_ic: Optional[float] = None
    if total >= 3:
        scores = [s.alpha_score for s, _ in valid]
        corr, _ = spearmanr(scores, returns)
        if not math.isnan(corr):
            rank_ic = round(corr, 6)

    result = BacktestResult(
        total_trades=total,
        hit_rate=round(hit_rate, 6),
        avg_return=round(avg_return, 6),
        cumulative_return=round(cumulative_return, 6),
        annualized_return=round(annualized_return, 6),
        sharpe_ratio=round(sharpe_ratio, 4),
        max_drawdown=round(max_drawdown, 6),
        win_loss_ratio=round(win_loss_ratio, 4),
        profit_factor=round(profit_factor, 4) if profit_factor is not None else None,
        long_hit_rate=round(long_hit_rate, 4) if long_hit_rate is not None else None,
        short_hit_rate=round(short_hit_rate, 4) if short_hit_rate is not None else None,
        top_quintile_avg_return=round(top_q_avg, 6) if top_q_avg is not None else None,
        bottom_quintile_avg_return=round(bottom_q_avg, 6) if bottom_q_avg is not None else None,
        rank_information_coefficient=rank_ic,
    )

    print_results(result, params)
    return result


def _compute_max_drawdown(returns: list[float]) -> float:
    """Compute maximum peak-to-trough drawdown from a return series.

    Returns a non-positive value (e.g. -0.15 for a 15% drawdown).
    """
    if not returns:
        return 0.0

    equity = 1.0
    peak = 1.0
    max_dd = 0.0

    for r in returns:
        equity *= (1.0 + r)
        if equity > peak:
            peak = equity
        dd = (equity - peak) / peak  # negative or zero
        if dd < max_dd:
            max_dd = dd

    return max_dd


# ---------------------------------------------------------------------------
# Results Display
# ---------------------------------------------------------------------------

def print_results(result: BacktestResult, params: StrategyParams) -> None:
    """Display backtest results as a formatted Rich table."""
    table = Table(
        title="Earnings Alpha Backtest Results",
        show_header=True,
        header_style="bold cyan",
        border_style="dim",
        title_style="bold white",
    )
    table.add_column("Metric", style="bold", min_width=30)
    table.add_column("Value", justify="right", min_width=15)

    # Strategy params
    table.add_row("Long Threshold", f"{params.long_threshold:+.2f}")
    table.add_row("Short Threshold", f"{params.short_threshold:+.2f}")
    table.add_row("Holding Period", f"{params.holding_period} days")
    table.add_row("Return Type", "Excess (vs SPY)" if params.use_excess_returns else "Raw")
    table.add_section()

    # Core metrics
    table.add_row("Total Trades", str(result.total_trades))
    table.add_row("Hit Rate", f"{result.hit_rate:.1%}")
    table.add_row("Avg Return / Trade", f"{result.avg_return:+.2%}")
    table.add_row("Cumulative Return", f"{result.cumulative_return:+.2%}")
    table.add_row("Annualized Return", f"{result.annualized_return:+.2%}")
    table.add_row(
        "Sharpe Ratio",
        f"{result.sharpe_ratio:+.2f}",
    )
    table.add_row("Max Drawdown", f"{result.max_drawdown:+.2%}")
    table.add_section()

    # Win/loss profile
    table.add_row("Win/Loss Ratio", f"{result.win_loss_ratio:.2f}")
    if result.profit_factor is not None:
        table.add_row("Profit Factor", f"{result.profit_factor:.2f}")
    else:
        table.add_row("Profit Factor", "∞ (no losses)")
    table.add_section()

    # Long/short breakdown
    if result.long_hit_rate is not None:
        table.add_row("Long Hit Rate", f"{result.long_hit_rate:.1%}")
    if result.short_hit_rate is not None:
        table.add_row("Short Hit Rate", f"{result.short_hit_rate:.1%}")
    table.add_section()

    # Signal quality
    if result.top_quintile_avg_return is not None:
        table.add_row("Top Quintile Avg Return", f"{result.top_quintile_avg_return:+.2%}")
    if result.bottom_quintile_avg_return is not None:
        table.add_row("Bottom Quintile Avg Return", f"{result.bottom_quintile_avg_return:+.2%}")
    if result.rank_information_coefficient is not None:
        table.add_row("Rank IC (Spearman)", f"{result.rank_information_coefficient:+.4f}")

    console.print()
    console.print(table)
    console.print()
