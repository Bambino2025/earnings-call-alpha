"""Domain models for the earnings call analysis pipeline.

All data flowing through the pipeline — from raw SEC filings through Claude analysis
to backtest results — is typed through these Pydantic v2 models.
"""

from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, computed_field, model_validator


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class SentimentRating(str, Enum):
    """Five-point sentiment scale for earnings call analysis."""

    very_bearish = "very_bearish"
    bearish = "bearish"
    neutral = "neutral"
    bullish = "bullish"
    very_bullish = "very_bullish"

    @property
    def score(self) -> float:
        """Map sentiment to a continuous score in [-1.0, 1.0]."""
        return {
            SentimentRating.very_bearish: -1.0,
            SentimentRating.bearish: -0.5,
            SentimentRating.neutral: 0.0,
            SentimentRating.bullish: 0.5,
            SentimentRating.very_bullish: 1.0,
        }[self]


class GuidanceDirection(str, Enum):
    """Direction of forward guidance relative to prior expectations."""

    raised = "raised"
    maintained = "maintained"
    lowered = "lowered"
    withdrawn = "withdrawn"
    not_provided = "not_provided"


class ManagementTone(str, Enum):
    """Qualitative assessment of management's communication style during the call."""

    confident = "confident"
    cautious = "cautious"
    defensive = "defensive"
    evasive = "evasive"
    transparent = "transparent"


# ---------------------------------------------------------------------------
# SEC Filing & Transcript
# ---------------------------------------------------------------------------

class FilingMetadata(BaseModel):
    """Metadata for an SEC EDGAR filing."""

    accession_number: str = Field(..., description="SEC accession number (e.g. 0001193125-24-012345)")
    filing_type: str = Field(..., description="Filing type code (e.g. 8-K, 10-Q)")
    filed_date: date = Field(..., description="Date the filing was submitted to EDGAR")
    accepted_datetime: Optional[datetime] = Field(
        None, description="Datetime the filing was accepted by EDGAR"
    )
    filing_url: str = Field(..., description="Full URL to the filing on EDGAR")
    company_cik: str = Field(..., description="Central Index Key for the filer")
    company_name: str = Field(..., description="Company name as registered with the SEC")


class EarningsTranscript(BaseModel):
    """A single earnings call transcript sourced from an SEC filing."""

    ticker: str = Field(..., description="Stock ticker symbol (e.g. AAPL)", min_length=1, max_length=10)
    company_name: str = Field(..., description="Full company name")
    fiscal_quarter: str = Field(
        ...,
        description="Fiscal quarter label (e.g. Q3 2024)",
        pattern=r"^Q[1-4]\s\d{4}$",
    )
    filing_date: date = Field(..., description="Date of the associated SEC filing")
    raw_text: str = Field(..., description="Full transcript text")
    filing_metadata: Optional[FilingMetadata] = Field(
        None, description="Source SEC filing metadata, if available"
    )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def word_count(self) -> int:
        """Approximate word count of the transcript."""
        return len(self.raw_text.split())


# ---------------------------------------------------------------------------
# Analysis Components
# ---------------------------------------------------------------------------

class TopicSentiment(BaseModel):
    """Sentiment assessment for a specific topic discussed on the call."""

    topic: str = Field(..., description="Topic name (e.g. 'Revenue Growth', 'Gross Margin')")
    sentiment: SentimentRating = Field(..., description="Assessed sentiment for this topic")
    confidence: float = Field(
        ..., ge=0.0, le=1.0, description="Model confidence in the sentiment assessment"
    )
    key_quotes: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="Up to 3 supporting quotes from the transcript",
    )
    reasoning: str = Field(..., description="Brief rationale for the sentiment rating")


class GuidanceAnalysis(BaseModel):
    """Analysis of a single forward-guidance metric from the call."""

    metric: str = Field(..., description="Guided metric (e.g. 'FY25 Revenue', 'Q4 EPS')")
    direction: GuidanceDirection = Field(..., description="Direction vs. prior guidance")
    prior_value: Optional[str] = Field(None, description="Previous guidance value or range")
    new_value: Optional[str] = Field(None, description="Updated guidance value or range")
    commentary: str = Field(..., description="Context or caveats around the guidance change")


class RiskFlag(BaseModel):
    """A risk factor surfaced during transcript analysis."""

    category: str = Field(
        ..., description="Risk category (e.g. 'Regulatory', 'Supply Chain', 'Key Person')"
    )
    severity: float = Field(
        ..., ge=0.0, le=1.0, description="Severity score where 0 = negligible, 1 = critical"
    )
    description: str = Field(..., description="Concise description of the risk")
    evidence: list[str] = Field(
        default_factory=list, description="Supporting quotes or data points from the transcript"
    )


# ---------------------------------------------------------------------------
# Complete Earnings Analysis
# ---------------------------------------------------------------------------

_TONE_SCORES: dict[ManagementTone, float] = {
    ManagementTone.confident: 0.5,
    ManagementTone.transparent: 0.3,
    ManagementTone.cautious: -0.1,
    ManagementTone.defensive: -0.4,
    ManagementTone.evasive: -0.6,
}

# Weights for the composite alpha score
_W_SENTIMENT = 0.40
_W_GUIDANCE = 0.35
_W_TONE = 0.15
_W_RISK = 0.10


class EarningsAnalysis(BaseModel):
    """Complete output of analyzing a single earnings call transcript.

    This is the primary artifact produced by the Claude analysis step and consumed
    by the signal generation and backtesting stages.
    """

    ticker: str = Field(..., description="Stock ticker symbol")
    fiscal_quarter: str = Field(..., description="Fiscal quarter label")
    analysis_timestamp: datetime = Field(
        ..., description="When this analysis was generated"
    )

    # Sentiment
    overall_sentiment: SentimentRating = Field(..., description="Headline sentiment rating")
    sentiment_score: float = Field(
        ..., ge=-1.0, le=1.0, description="Numeric sentiment score in [-1, 1]"
    )
    topic_sentiments: list[TopicSentiment] = Field(
        default_factory=list, description="Per-topic sentiment breakdown"
    )

    # Guidance
    guidance_items: list[GuidanceAnalysis] = Field(
        default_factory=list, description="Individual guidance metric analyses"
    )
    guidance_score: float = Field(
        ...,
        ge=-1.0,
        le=1.0,
        description="Composite guidance score: positive = net raised, negative = net lowered",
    )

    # Tone
    management_tone: ManagementTone = Field(
        ..., description="Assessed management communication tone"
    )
    tone_confidence: float = Field(
        ..., ge=0.0, le=1.0, description="Confidence in the tone assessment"
    )
    tone_reasoning: str = Field(..., description="Explanation of tone assessment")

    # Risk
    risk_flags: list[RiskFlag] = Field(
        default_factory=list, description="Identified risk factors"
    )

    # Summary
    executive_summary: str = Field(
        ..., description="2-3 sentence executive summary of the earnings call"
    )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def composite_alpha_score(self) -> float:
        """Weighted composite signal combining sentiment, guidance, tone, and risk.

        Components and weights:
            - Sentiment score (40%): direct numeric sentiment in [-1, 1]
            - Guidance score  (35%): composite guidance direction in [-1, 1]
            - Tone score      (15%): mapped from ManagementTone enum
            - Risk penalty    (10%): mean severity of flagged risks, applied as drag

        Returns a value clamped to [-1.0, 1.0] where positive = bullish alpha signal.
        """
        tone_score = _TONE_SCORES.get(self.management_tone, 0.0)

        risk_penalty = 0.0
        if self.risk_flags:
            mean_severity = sum(r.severity for r in self.risk_flags) / len(self.risk_flags)
            risk_penalty = mean_severity  # in [0, 1] — applied as negative drag

        raw = (
            _W_SENTIMENT * self.sentiment_score
            + _W_GUIDANCE * self.guidance_score
            + _W_TONE * tone_score
            - _W_RISK * risk_penalty
        )
        return max(-1.0, min(1.0, round(raw, 6)))


# ---------------------------------------------------------------------------
# Market Data & Returns
# ---------------------------------------------------------------------------

class PriceWindow(BaseModel):
    """Stock and benchmark prices around an earnings event for return computation.

    All prices are closing prices. Horizons are in trading days relative to the
    earnings call date.
    """

    ticker: str = Field(..., description="Stock ticker symbol")
    event_date: date = Field(..., description="Earnings call / filing date")
    benchmark_ticker: str = Field(default="SPY", description="Benchmark index ticker")

    # Stock prices
    price_t_minus_1: float = Field(..., gt=0, description="Stock close at T-1")
    price_t_plus_1: Optional[float] = Field(None, gt=0, description="Stock close at T+1")
    price_t_plus_2: Optional[float] = Field(None, gt=0, description="Stock close at T+2")
    price_t_plus_5: Optional[float] = Field(None, gt=0, description="Stock close at T+5")
    price_t_plus_10: Optional[float] = Field(None, gt=0, description="Stock close at T+10")
    price_t_plus_21: Optional[float] = Field(None, gt=0, description="Stock close at T+21")

    # Benchmark prices
    bench_t_minus_1: float = Field(..., gt=0, description="Benchmark close at T-1")
    bench_t_plus_1: Optional[float] = Field(None, gt=0, description="Benchmark close at T+1")
    bench_t_plus_2: Optional[float] = Field(None, gt=0, description="Benchmark close at T+2")
    bench_t_plus_5: Optional[float] = Field(None, gt=0, description="Benchmark close at T+5")
    bench_t_plus_10: Optional[float] = Field(None, gt=0, description="Benchmark close at T+10")
    bench_t_plus_21: Optional[float] = Field(None, gt=0, description="Benchmark close at T+21")

    def _get_price(self, prefix: str, horizon: int) -> Optional[float]:
        """Look up a price field by prefix ('price' or 'bench') and horizon."""
        if horizon == -1:
            return getattr(self, f"{prefix}_t_minus_1")
        field_name = f"{prefix}_t_plus_{horizon}"
        return getattr(self, field_name, None)

    def raw_return(self, horizon: int) -> Optional[float]:
        """Percentage return of the stock from T-1 to T+horizon.

        Args:
            horizon: Trading days after the event (1, 2, 5, 10, or 21).

        Returns:
            Decimal return (e.g. 0.05 for +5%), or None if price unavailable.
        """
        exit_price = self._get_price("price", horizon)
        if exit_price is None:
            return None
        return (exit_price - self.price_t_minus_1) / self.price_t_minus_1

    def excess_return(self, horizon: int) -> Optional[float]:
        """Stock return minus benchmark return from T-1 to T+horizon.

        Args:
            horizon: Trading days after the event (1, 2, 5, 10, or 21).

        Returns:
            Excess decimal return, or None if any price is unavailable.
        """
        stock_ret = self.raw_return(horizon)
        bench_exit = self._get_price("bench", horizon)
        if stock_ret is None or bench_exit is None:
            return None
        bench_ret = (bench_exit - self.bench_t_minus_1) / self.bench_t_minus_1
        return stock_ret - bench_ret


# ---------------------------------------------------------------------------
# Trade Signals & Backtest Results
# ---------------------------------------------------------------------------

class TradeSignal(BaseModel):
    """A single trade signal generated from an earnings analysis."""

    ticker: str = Field(..., description="Stock ticker symbol")
    signal_date: date = Field(..., description="Date the signal was generated")
    direction: str = Field(
        ..., pattern=r"^(long|short)$", description="Trade direction: 'long' or 'short'"
    )
    alpha_score: float = Field(
        ..., ge=-1.0, le=1.0, description="Composite alpha score that triggered this signal"
    )
    entry_price: Optional[float] = Field(None, gt=0, description="Entry price at signal execution")
    exit_price: Optional[float] = Field(None, gt=0, description="Exit price at position close")
    holding_period_days: Optional[int] = Field(
        None, ge=1, description="Number of trading days the position was held"
    )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def realized_return(self) -> Optional[float]:
        """Realized percentage return, accounting for trade direction."""
        if self.entry_price is None or self.exit_price is None:
            return None
        raw = (self.exit_price - self.entry_price) / self.entry_price
        return raw if self.direction == "long" else -raw


class BacktestResult(BaseModel):
    """Aggregate performance metrics from backtesting the alpha strategy."""

    # Core metrics
    total_trades: int = Field(..., ge=0, description="Total number of trades executed")
    hit_rate: float = Field(
        ..., ge=0.0, le=1.0, description="Fraction of trades with positive returns"
    )
    avg_return: float = Field(..., description="Mean return across all trades")
    cumulative_return: float = Field(..., description="Compounded cumulative return")
    annualized_return: float = Field(..., description="Annualized return assuming 252 trading days")
    sharpe_ratio: float = Field(..., description="Annualized Sharpe ratio (rf=0)")
    max_drawdown: float = Field(
        ..., le=0.0, description="Maximum peak-to-trough drawdown (negative value)"
    )

    # Win / loss profile
    win_loss_ratio: float = Field(
        ..., ge=0.0, description="Average win size / average loss size"
    )
    profit_factor: Optional[float] = Field(
        None,
        ge=0.0,
        description="Gross profit / gross loss; None if no losing trades",
    )

    # Long / short breakdown
    long_hit_rate: Optional[float] = Field(
        None, ge=0.0, le=1.0, description="Hit rate for long trades only"
    )
    short_hit_rate: Optional[float] = Field(
        None, ge=0.0, le=1.0, description="Hit rate for short trades only"
    )

    # Quintile analysis
    top_quintile_avg_return: Optional[float] = Field(
        None, description="Average return of top-quintile signals (strongest bullish)"
    )
    bottom_quintile_avg_return: Optional[float] = Field(
        None, description="Average return of bottom-quintile signals (strongest bearish)"
    )

    # Signal quality
    rank_information_coefficient: Optional[float] = Field(
        None,
        ge=-1.0,
        le=1.0,
        description="Spearman rank correlation between alpha scores and realized returns",
    )

    @model_validator(mode="after")
    def _validate_drawdown_sign(self) -> BacktestResult:
        """Ensure max_drawdown is non-positive (it represents a loss)."""
        if self.max_drawdown > 0:
            raise ValueError("max_drawdown must be <= 0")
        return self
