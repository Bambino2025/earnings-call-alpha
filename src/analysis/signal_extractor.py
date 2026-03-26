"""Pipeline orchestrator: from tickers to backtest results in one call."""

from __future__ import annotations

from datetime import date
from typing import Optional

import pandas as pd
from rich.console import Console
from rich.table import Table

from src.analysis.sentiment_analyzer import analyze_batch
from src.backtest.engine import StrategyParams, generate_signals, run_backtest
from src.edgar.transcript_fetcher import build_transcripts
from src.market_data.price_fetcher import get_price_window, get_price_windows_batch
from src.models.schemas import BacktestResult, EarningsAnalysis, TradeSignal

console = Console()


def run_pipeline(
    tickers: list[str],
    start_date: date,
    end_date: date,
    max_transcripts_per_ticker: int = 8,
    params: Optional[StrategyParams] = None,
) -> tuple[list[EarningsAnalysis], list[TradeSignal], Optional[BacktestResult]]:
    """Run the full earnings alpha pipeline: fetch → analyze → price → backtest.

    Args:
        tickers: Stock ticker symbols to analyze.
        start_date: Start of the date range for filings.
        end_date: End of the date range for filings.
        max_transcripts_per_ticker: Maximum transcripts to fetch per ticker.
        params: Strategy parameters. Uses defaults if None.

    Returns:
        Tuple of (all analyses, trade signals, backtest result or None).
    """
    if params is None:
        params = StrategyParams()

    # ------------------------------------------------------------------
    # Step 1: Fetch transcripts from EDGAR
    # ------------------------------------------------------------------
    console.rule("[bold white]Step 1/4: Fetching Transcripts from SEC EDGAR")
    all_transcripts = []
    for ticker in tickers:
        transcripts = build_transcripts(
            ticker, start_date, end_date, max_transcripts=max_transcripts_per_ticker
        )
        all_transcripts.extend(transcripts)
    console.log(f"[bold]Total transcripts: {len(all_transcripts)}[/]")

    if not all_transcripts:
        console.log("[red]No transcripts found. Check tickers and date range.[/]")
        return [], [], None

    # ------------------------------------------------------------------
    # Step 2: Analyze with Claude
    # ------------------------------------------------------------------
    console.rule("[bold white]Step 2/4: Analyzing Transcripts with Claude")
    analyses = analyze_batch(all_transcripts)

    if not analyses:
        console.log("[red]No analyses completed successfully.[/]")
        return [], [], None

    # ------------------------------------------------------------------
    # Step 3: Fetch market price data
    # ------------------------------------------------------------------
    console.rule("[bold white]Step 3/4: Fetching Market Price Data")
    events = []
    for t in all_transcripts:
        events.append((t.ticker.upper(), t.filing_date))
    # Deduplicate
    events = list(set(events))

    price_windows = get_price_windows_batch(events)

    if not price_windows:
        console.log("[red]No price data available. Cannot generate signals.[/]")
        return analyses, [], None

    # ------------------------------------------------------------------
    # Step 4: Generate signals and run backtest
    # ------------------------------------------------------------------
    console.rule("[bold white]Step 4/4: Backtesting Alpha Strategy")
    signals = generate_signals(analyses, price_windows, params)
    result = run_backtest(signals, params) if signals else None

    # ------------------------------------------------------------------
    # Signal Leaderboard
    # ------------------------------------------------------------------
    _print_signal_leaderboard(analyses)

    return analyses, signals, result


def _print_signal_leaderboard(analyses: list[EarningsAnalysis]) -> None:
    """Print analyses ranked by composite alpha score with colored ASCII bars."""
    if not analyses:
        return

    sorted_analyses = sorted(analyses, key=lambda a: a.composite_alpha_score, reverse=True)

    table = Table(
        title="Signal Leaderboard",
        show_header=True,
        header_style="bold cyan",
        border_style="dim",
        title_style="bold white",
    )
    table.add_column("Rank", justify="right", style="dim", width=4)
    table.add_column("Ticker", style="bold", width=6)
    table.add_column("Quarter", width=8)
    table.add_column("Sentiment", width=13)
    table.add_column("Guidance", justify="right", width=9)
    table.add_column("Tone", width=12)
    table.add_column("Alpha", justify="right", width=8)
    table.add_column("Signal", width=25)

    max_abs = max(abs(a.composite_alpha_score) for a in sorted_analyses) or 1.0

    for rank, analysis in enumerate(sorted_analyses, 1):
        score = analysis.composite_alpha_score

        # Build ASCII bar: green for positive, red for negative
        bar_len = int(abs(score) / max_abs * 20)
        if score > 0:
            bar = f"[green]{'█' * bar_len}{'░' * (20 - bar_len)}[/] {score:+.3f}"
        elif score < 0:
            bar = f"[red]{'█' * bar_len}{'░' * (20 - bar_len)}[/] {score:+.3f}"
        else:
            bar = f"[dim]{'░' * 20}[/]  0.000"

        table.add_row(
            str(rank),
            analysis.ticker,
            analysis.fiscal_quarter,
            analysis.overall_sentiment.value,
            f"{analysis.guidance_score:+.2f}",
            analysis.management_tone.value,
            f"{score:+.4f}",
            bar,
        )

    console.print()
    console.print(table)
    console.print()


def analyses_to_dataframe(analyses: list[EarningsAnalysis]) -> pd.DataFrame:
    """Flatten earnings analyses into a pandas DataFrame for research.

    Each row is one earnings call analysis with scalar fields extracted
    from the nested Pydantic models.
    """
    rows = []
    for a in analyses:
        row = {
            "ticker": a.ticker,
            "fiscal_quarter": a.fiscal_quarter,
            "analysis_timestamp": a.analysis_timestamp,
            "overall_sentiment": a.overall_sentiment.value,
            "sentiment_score": a.sentiment_score,
            "guidance_score": a.guidance_score,
            "management_tone": a.management_tone.value,
            "tone_confidence": a.tone_confidence,
            "num_topics": len(a.topic_sentiments),
            "num_guidance_items": len(a.guidance_items),
            "num_risk_flags": len(a.risk_flags),
            "avg_risk_severity": (
                sum(r.severity for r in a.risk_flags) / len(a.risk_flags)
                if a.risk_flags
                else 0.0
            ),
            "composite_alpha_score": a.composite_alpha_score,
            "executive_summary": a.executive_summary,
        }
        rows.append(row)

    return pd.DataFrame(rows)
