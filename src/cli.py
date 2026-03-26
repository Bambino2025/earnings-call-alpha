"""CLI entry point for the earnings call alpha analyzer.

Runnable as:
    python -m src.cli --tickers AAPL MSFT --start-date 2024-01-01
    eca-analyze --tickers AAPL MSFT --start-date 2024-01-01
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, timedelta

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from src.analysis.signal_extractor import analyses_to_dataframe, run_pipeline
from src.backtest.engine import StrategyParams
from src.utils.config import get_config

console = Console()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="eca-analyze",
        description="Earnings Call Alpha — AI-powered earnings transcript analysis and backtesting",
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        required=True,
        help="Stock ticker symbols to analyze (e.g. AAPL MSFT GOOG)",
    )
    parser.add_argument(
        "--start-date",
        type=date.fromisoformat,
        default=date.today() - timedelta(days=365),
        help="Start date for filing search (YYYY-MM-DD, default: 1 year ago)",
    )
    parser.add_argument(
        "--end-date",
        type=date.fromisoformat,
        default=date.today(),
        help="End date for filing search (YYYY-MM-DD, default: today)",
    )
    parser.add_argument(
        "--quarters",
        type=int,
        default=8,
        help="Max transcripts per ticker (default: 8)",
    )
    parser.add_argument(
        "--holding-period",
        type=int,
        choices=[1, 2, 5, 10, 21],
        default=5,
        help="Holding period in trading days (default: 5)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.15,
        help="Alpha score threshold for signal generation (default: 0.15)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Save full analysis results to JSON file",
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Export flattened analyses to CSV file",
    )
    return parser.parse_args(argv)


def _validate_config() -> bool:
    """Check config and print helpful messages for missing keys."""
    cfg = get_config()
    errors = cfg.validate()
    if not errors:
        return True

    console.print()
    console.print("[bold red]Configuration errors:[/]")
    for err in errors:
        console.print(f"  [red]✗[/] {err}")
    console.print()
    console.print("[dim]Fix these in your .env file. See .env.example for reference.[/]")
    console.print()
    return False


def _print_header(args: argparse.Namespace) -> None:
    """Print a run configuration header."""
    cfg = get_config()
    lines = Text()
    lines.append("Tickers:         ", style="dim")
    lines.append(", ".join(t.upper() for t in args.tickers), style="bold white")
    lines.append("\n")
    lines.append("Date Range:      ", style="dim")
    lines.append(f"{args.start_date} to {args.end_date}", style="white")
    lines.append("\n")
    lines.append("Max Quarters:    ", style="dim")
    lines.append(str(args.quarters), style="white")
    lines.append("\n")
    lines.append("Holding Period:  ", style="dim")
    lines.append(f"{args.holding_period} trading days", style="white")
    lines.append("\n")
    lines.append("Threshold:       ", style="dim")
    lines.append(f"±{args.threshold:.2f}", style="white")
    lines.append("\n")
    lines.append("Model:           ", style="dim")
    lines.append(cfg.claude_model, style="white")

    console.print()
    console.print(Panel(lines, title="[bold]Earnings Call Alpha Analyzer[/]", border_style="cyan"))
    console.print()


def main(argv: list[str] | None = None) -> None:
    """Main entry point for the CLI."""
    args = _parse_args(argv)

    if not _validate_config():
        sys.exit(1)

    _print_header(args)

    params = StrategyParams(
        long_threshold=args.threshold,
        short_threshold=-args.threshold,
        holding_period=args.holding_period,
    )

    analyses, signals, result = run_pipeline(
        tickers=[t.upper() for t in args.tickers],
        start_date=args.start_date,
        end_date=args.end_date,
        max_transcripts_per_ticker=args.quarters,
        params=params,
    )

    # Save JSON output
    if args.output and analyses:
        output_data = {
            "analyses": [a.model_dump(mode="json") for a in analyses],
            "signals": [s.model_dump(mode="json") for s in signals],
            "backtest": result.model_dump(mode="json") if result else None,
        }
        with open(args.output, "w") as f:
            json.dump(output_data, f, indent=2, default=str)
        console.log(f"[green]Results saved to {args.output}[/]")

    # Export CSV
    if args.csv and analyses:
        df = analyses_to_dataframe(analyses)
        df.to_csv(args.csv, index=False)
        console.log(f"[green]DataFrame exported to {args.csv}[/]")

    if not analyses:
        console.print("[yellow]No analyses completed. Check your tickers and date range.[/]")
        sys.exit(1)

    console.print("[bold green]Done.[/]")


if __name__ == "__main__":
    main()
