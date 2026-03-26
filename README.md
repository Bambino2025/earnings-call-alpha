# Earnings Call Alpha

**AI-powered earnings call analysis and alpha signal extraction pipeline using Claude, SEC EDGAR, and quantitative backtesting.**

Earnings Call Alpha fetches earnings call transcripts from SEC EDGAR, analyzes them with Claude to extract structured sentiment, guidance, tone, and risk signals, then backtests a systematic long/short equity strategy against historical market data. It includes a full Streamlit dashboard for interactive exploration.

---

## Thesis: Why LLMs Outperform Traditional NLP for Earnings Calls

Traditional NLP approaches to earnings call analysis — VADER sentiment scoring, FinBERT embeddings, Loughran-McDonald dictionary lookups — treat transcripts as bags of words or sequences of tokens. They fail to capture the signals that experienced analysts actually trade on:

**Hedging language and qualifier stacking.** When a CFO says "we remain cautiously optimistic about the trajectory of our margins, subject to the macro environment," traditional sentiment tools score "optimistic" as positive and move on. An LLM recognizes three hedges in one sentence — *cautiously*, *trajectory* (not "level"), and the macro disclaimer — and correctly flags this as soft guidance.

**Non-answers in Q&A.** The highest-alpha signal in an earnings call is often what management *doesn't* say. When an analyst asks about customer churn and the CEO pivots to "net new logos," that evasion is invisible to keyword-based models. LLMs can identify the question topic, detect the pivot, and flag the non-answer as a risk signal.

**Relative guidance framing.** "We expect revenue growth to moderate slightly from current levels" is bearish if current growth is 30% (still implies ~25%+) but could be neutral if current growth is 8%. LLMs process the full context window — including the actual numbers discussed earlier in the call — and produce calibrated directional scores.

**Cross-topic interactions.** Revenue guidance raised + gross margin guidance lowered + defensive tone on pricing questions = a company buying growth at the expense of profitability. This interaction effect across topics, guidance metrics, and management behavior is exactly what multi-dimensional LLM analysis captures and what single-axis NLP tools miss entirely.

This project uses Claude's extended context window to analyze full transcripts in a single pass, preserving the cross-referencing context that makes these compound signals detectable.

---

## Architecture

```
┌──────────────────────┐     ┌──────────────────────┐     ┌──────────────────────┐     ┌──────────────────────┐
│    SEC EDGAR         │     │    Claude Analysis    │     │    Market Data       │     │    Backtest Engine   │
│                      │     │                       │     │                      │     │                      │
│  • Ticker → CIK     │────▶│  • System prompt:     │────▶│  • yfinance prices   │────▶│  • Signal generation │
│  • 8-K/10-Q/10-K    │     │    equity analyst      │     │  • T-1 to T+21      │     │  • Long/short filter │
│  • HTML → text       │     │  • Structured JSON    │     │  • SPY benchmark     │     │  • Hit rate, Sharpe  │
│  • Rate limiting     │     │  • Sentiment, tone,   │     │  • Trading-day aware │     │  • Max drawdown      │
│  • Disk caching      │     │    guidance, risk      │     │  • Excess returns    │     │  • Quintile analysis │
│                      │     │  • Alpha score        │     │                      │     │  • Rank IC           │
└──────────────────────┘     └──────────────────────┘     └──────────────────────┘     └──────────────────────┘
         │                            │                            │                            │
         ▼                            ▼                            ▼                            ▼
   data/transcripts/            data/analyses/              PriceWindow objects          BacktestResult +
   (cached JSON)                (cached JSON)               (in memory)                 Rich table output
```

Each stage is independently cacheable. Re-running the pipeline for the same tickers skips EDGAR fetching and Claude analysis, making iteration on strategy parameters fast.

---

## Quick Start

### Prerequisites

- Python 3.10+
- An [Anthropic API key](https://console.anthropic.com/)
- A real name and email for SEC EDGAR's [fair access policy](https://www.sec.gov/os/accessing-edgar-data)

### Installation

```bash
git clone https://github.com/yourusername/earnings-call-alpha.git
cd earnings-call-alpha
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### Configuration

```bash
cp .env.example .env
# Edit .env with your actual values:
#   ANTHROPIC_API_KEY=sk-ant-...
#   SEC_EDGAR_USER_AGENT="Your Name you@email.com"
```

### Run the CLI

```bash
# Analyze Apple and Microsoft, last 12 months, 5-day holding period
eca-analyze --tickers AAPL MSFT --holding-period 5 --threshold 0.15

# Analyze with custom date range and export results
eca-analyze --tickers NVDA GOOG META --start-date 2024-01-01 --end-date 2024-12-31 \
  --output results.json --csv analysis.csv

# Or run directly
python -m src.cli --tickers AAPL --quarters 4
```

### Launch the Dashboard

```bash
python -m streamlit run dashboard/app.py
```

Open `http://localhost:8501` to explore results interactively — run live analyses or upload a previously saved `results.json`.

---

## Sample Output

### Signal Leaderboard

```
                          Signal Leaderboard
┏━━━━━━┳━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃ Rank ┃ Ticker ┃ Quarter  ┃ Sentiment    ┃ Guidance  ┃ Tone        ┃ Alpha    ┃ Signal                    ┃
┡━━━━━━╇━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│    1 │ NVDA   │ Q3 2024  │ very_bullish │     +0.85 │ confident   │  +0.5765 │ ████████████████████ +0.577│
│    2 │ AAPL   │ Q4 2024  │ bullish      │     +0.45 │ transparent │  +0.3220 │ ███████████░░░░░░░░░ +0.322│
│    3 │ GOOG   │ Q3 2024  │ neutral      │     +0.10 │ cautious    │  +0.0255 │ █░░░░░░░░░░░░░░░░░░░ +0.026│
│    4 │ META   │ Q3 2024  │ bearish      │     -0.30 │ defensive   │  -0.2810 │ ██████████░░░░░░░░░░ -0.281│
└──────┴────────┴──────────┴──────────────┴───────────┴─────────────┴──────────┴───────────────────────────┘
```

### Backtest Results

```
                Earnings Alpha Backtest Results
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━┓
┃ Metric                         ┃           Value ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━┩
│ Long Threshold                 │           +0.15 │
│ Short Threshold                │           -0.15 │
│ Holding Period                 │          5 days │
│ Return Type                    │ Excess (vs SPY) │
├────────────────────────────────┼─────────────────┤
│ Total Trades                   │              18 │
│ Hit Rate                       │          66.7%  │
│ Avg Return / Trade             │          +1.42% │
│ Cumulative Return              │         +28.73% │
│ Annualized Return              │         +82.15% │
│ Sharpe Ratio                   │           +2.14 │
│ Max Drawdown                   │          -6.32% │
├────────────────────────────────┼─────────────────┤
│ Win/Loss Ratio                 │            2.35 │
│ Profit Factor                  │            3.12 │
├────────────────────────────────┼─────────────────┤
│ Long Hit Rate                  │          72.7%  │
│ Short Hit Rate                 │          57.1%  │
├────────────────────────────────┼─────────────────┤
│ Top Quintile Avg Return        │          +3.85% │
│ Bottom Quintile Avg Return     │          -0.62% │
│ Rank IC (Spearman)             │         +0.3841 │
└────────────────────────────────┴─────────────────┘
```

### Example Analysis JSON (NVDA Q3 2024)

```json
{
  "ticker": "NVDA",
  "fiscal_quarter": "Q3 2024",
  "overall_sentiment": "very_bullish",
  "sentiment_score": 0.85,
  "topic_sentiments": [
    {
      "topic": "Data Center Revenue",
      "sentiment": "very_bullish",
      "confidence": 0.95,
      "key_quotes": ["Data center revenue was $14.5 billion, up 279% year-over-year"],
      "reasoning": "Unprecedented acceleration driven by AI infrastructure demand"
    },
    {
      "topic": "Gross Margin",
      "sentiment": "bullish",
      "confidence": 0.80,
      "key_quotes": ["Non-GAAP gross margin was 75.0%"],
      "reasoning": "Margins holding despite massive volume ramp"
    }
  ],
  "guidance_items": [
    {
      "metric": "Q4 FY25 Revenue",
      "direction": "raised",
      "prior_value": "$16.0B consensus",
      "new_value": "$20.0B ± 2%",
      "commentary": "25% beat vs Street expectations, driven by Blackwell ramp"
    }
  ],
  "guidance_score": 0.85,
  "management_tone": "confident",
  "tone_confidence": 0.92,
  "composite_alpha_score": 0.5765,
  "executive_summary": "NVIDIA delivered a blowout quarter with data center revenue up 279% YoY to $14.5B and guided Q4 revenue to $20B, 25% above consensus. The key risk is supply constraint on Blackwell GPUs, but management's confident tone and specific customer deployment timelines suggest this is a demand signal, not an execution concern."
}
```

---

## Project Structure

```
earnings-call-alpha/
├── src/
│   ├── models/
│   │   └── schemas.py          # Pydantic v2 domain models (enums, analysis, backtest)
│   ├── edgar/
│   │   └── transcript_fetcher.py  # SEC EDGAR integration with rate limiting
│   ├── analysis/
│   │   ├── sentiment_analyzer.py  # Claude prompt engineering and response parsing
│   │   └── signal_extractor.py    # Pipeline orchestrator and signal leaderboard
│   ├── market_data/
│   │   └── price_fetcher.py    # yfinance price windows with trading-day alignment
│   ├── backtest/
│   │   └── engine.py           # Strategy execution and performance analytics
│   ├── utils/
│   │   └── config.py           # Environment configuration with validation
│   └── cli.py                  # argparse CLI entry point
├── dashboard/
│   └── app.py                  # Streamlit interactive dashboard
├── tests/
│   ├── test_backtest.py        # Models, signals, and engine tests
│   └── test_analyzer.py        # Response parsing and preprocessor tests
├── data/                       # Runtime data (gitignored)
│   ├── transcripts/            # Cached raw transcripts
│   ├── analyses/               # Cached Claude analysis results
│   └── cache/                  # General cache
├── pyproject.toml              # Project config, dependencies, tool settings
├── .env.example                # Environment variable template
└── .gitignore
```

---

## Key Design Decisions

### Why Claude over GPT-4 or open-source models?

Claude's 200K token context window can process an entire earnings call transcript (~30-50K tokens) in a single pass. This matters because the alpha signal often lives in the *interaction* between prepared remarks and Q&A — a guidance raise in the script paired with an evasive answer on sustainability of that raise during Q&A. Multi-pass or chunked approaches lose this cross-reference. Claude's instruction-following also produces reliably parseable structured JSON, which is critical for a quantitative pipeline.

### Why structured JSON prompting?

The analysis prompt specifies an exact JSON schema with field-level instructions. This is preferable to free-text analysis for three reasons: (1) it eliminates brittle regex parsing of prose, (2) it forces comprehensive coverage — the model must produce a sentiment score, guidance items, tone assessment, and risk flags for every call, and (3) it enables direct validation through Pydantic, catching malformed outputs before they enter the backtest.

### Why a weighted composite alpha score?

The composite score (40% sentiment + 35% guidance + 15% tone + 10% risk penalty) is informed by the post-earnings announcement drift (PEAD) literature:

- **Ball & Brown (1968)** established that earnings surprises predict abnormal returns for 60+ trading days post-announcement — our sentiment and guidance components capture this.
- **Bernard & Thomas (1989)** showed the market underreacts to earnings information, with drift concentrated in the first 5-21 trading days — our configurable holding period (default 5 days) targets this window.
- **Brockman, Li & Price (2015)** demonstrated that management tone in conference calls contains incremental information beyond the earnings numbers themselves — motivating the 15% tone weight.

The risk penalty (10% drag from mean flagged risk severity) acts as a position-sizing discount: a bullish signal with material risk flags generates a weaker long signal, reflecting how a portfolio manager would actually size the position.

---

## Extending the Project

**Multi-factor integration.** The composite alpha score can be combined with traditional quant factors (momentum, value, quality) as an additional signal. Export the DataFrame via `--csv` and merge with your factor model.

**Real-time pipeline.** Replace the batch CLI with a streaming architecture: monitor EDGAR RSS feeds for new 8-K filings, trigger Claude analysis on arrival, and push trade signals to an execution system. The caching layer already supports incremental updates.

**Weight optimization.** The current 40/35/15/10 weights are heuristic. With sufficient backtest data, optimize the weights using walk-forward cross-validation to maximize out-of-sample Rank IC. The `analyses_to_dataframe()` function exports the data needed for this analysis.

**Alternative transcript sources.** The `load_transcript_from_file()` function accepts plain-text transcripts from any source — Seeking Alpha, Bloomberg, FactSet, or proprietary databases. This bypasses EDGAR entirely for teams with existing data pipelines.

**Sector-specific prompts.** The current prompt is sector-agnostic. For concentrated portfolios, create sector-specific system prompts that focus on the metrics that matter: same-store sales for retail, NRR for SaaS, NPLs for banks, reserve replacement for energy.

---

## Running Tests

```bash
# Run full test suite with coverage
pytest tests/ -v

# Run specific test files
pytest tests/test_backtest.py -v
pytest tests/test_analyzer.py -v
```

All 33 tests run without API calls using synthetic data and mock responses.

---

## Disclaimer

This project is for **educational and research purposes only**. It is not investment advice. The backtest results shown are hypothetical and do not guarantee future performance. Past performance of any trading strategy does not indicate future results. Always conduct your own due diligence before making investment decisions.

The composite alpha score and trading signals generated by this system should not be used as the sole basis for any investment decision. Markets are complex adaptive systems and no model captures all relevant information.

---

## License

MIT License. See [LICENSE](LICENSE) for details.

---

## Built With

| Component | Technology |
|-----------|-----------|
| AI Analysis | [Claude](https://anthropic.com) (Anthropic) via `anthropic` SDK |
| Data Source | [SEC EDGAR](https://www.sec.gov/edgar) EFTS + Submissions API |
| Market Data | [yfinance](https://github.com/ranaroussi/yfinance) |
| Data Models | [Pydantic v2](https://docs.pydantic.dev/) |
| Dashboard | [Streamlit](https://streamlit.io/) + [Plotly](https://plotly.com/) |
| Statistics | [SciPy](https://scipy.org/) (Spearman rank correlation) |
| CLI Output | [Rich](https://github.com/Textualize/rich) |
| Resilience | [Tenacity](https://github.com/jd/tenacity) (retry with backoff) |
| Testing | [pytest](https://pytest.org/) + [pytest-cov](https://pytest-cov.readthedocs.io/) |
