"""Tests for domain models, signal generation, and backtesting engine."""

from __future__ import annotations

from datetime import date, datetime

import pytest

from src.backtest.engine import (
    StrategyParams,
    _compute_max_drawdown,
    generate_signals,
    run_backtest,
)
from src.models.schemas import (
    EarningsAnalysis,
    ManagementTone,
    PriceWindow,
    RiskFlag,
    SentimentRating,
    TradeSignal,
)


# ---------------------------------------------------------------------------
# Helpers — synthetic object builders
# ---------------------------------------------------------------------------

def make_analysis(
    ticker: str = "TEST",
    sentiment: SentimentRating = SentimentRating.neutral,
    sentiment_score: float = 0.0,
    guidance_score: float = 0.0,
    tone: ManagementTone = ManagementTone.transparent,
    risk_flags: list[RiskFlag] | None = None,
) -> EarningsAnalysis:
    """Build a synthetic EarningsAnalysis with controllable signal inputs."""
    return EarningsAnalysis(
        ticker=ticker,
        fiscal_quarter="Q1 2024",
        analysis_timestamp=datetime(2024, 5, 1),
        overall_sentiment=sentiment,
        sentiment_score=sentiment_score,
        guidance_score=guidance_score,
        management_tone=tone,
        tone_confidence=0.8,
        tone_reasoning="test",
        risk_flags=risk_flags or [],
        executive_summary="Test summary.",
    )


def make_price_window(
    ticker: str = "TEST",
    event_date: date = date(2024, 5, 1),
    base_price: float = 100.0,
    pct_change: float = 0.05,
    bench_pct: float = 0.01,
) -> PriceWindow:
    """Build a PriceWindow where all horizons move by a fixed percentage."""
    stock_exit = base_price * (1 + pct_change)
    bench_base = 400.0
    bench_exit = bench_base * (1 + bench_pct)
    return PriceWindow(
        ticker=ticker,
        event_date=event_date,
        price_t_minus_1=base_price,
        price_t_plus_1=stock_exit,
        price_t_plus_2=stock_exit,
        price_t_plus_5=stock_exit,
        price_t_plus_10=stock_exit,
        price_t_plus_21=stock_exit,
        bench_t_minus_1=bench_base,
        bench_t_plus_1=bench_exit,
        bench_t_plus_2=bench_exit,
        bench_t_plus_5=bench_exit,
        bench_t_plus_10=bench_exit,
        bench_t_plus_21=bench_exit,
    )


# ---------------------------------------------------------------------------
# Composite alpha score tests
# ---------------------------------------------------------------------------

class TestCompositeAlphaScore:
    def test_bullish_inputs_produce_positive_score(self):
        a = make_analysis(
            sentiment_score=0.8,
            guidance_score=0.7,
            tone=ManagementTone.confident,
        )
        assert a.composite_alpha_score > 0

    def test_bearish_inputs_produce_negative_score(self):
        a = make_analysis(
            sentiment_score=-0.8,
            guidance_score=-0.7,
            tone=ManagementTone.evasive,
            risk_flags=[RiskFlag(category="Test", severity=0.9, description="bad")],
        )
        assert a.composite_alpha_score < 0

    def test_neutral_inputs_near_zero(self):
        a = make_analysis(
            sentiment_score=0.0,
            guidance_score=0.0,
            tone=ManagementTone.cautious,  # tone score = -0.1
        )
        assert abs(a.composite_alpha_score) < 0.1

    def test_score_bounded_minus_one_to_one(self):
        # Max bullish
        bull = make_analysis(sentiment_score=1.0, guidance_score=1.0, tone=ManagementTone.confident)
        assert -1.0 <= bull.composite_alpha_score <= 1.0

        # Max bearish
        bear = make_analysis(
            sentiment_score=-1.0,
            guidance_score=-1.0,
            tone=ManagementTone.evasive,
            risk_flags=[RiskFlag(category="X", severity=1.0, description="x")],
        )
        assert -1.0 <= bear.composite_alpha_score <= 1.0

    def test_risk_flags_reduce_score(self):
        no_risk = make_analysis(sentiment_score=0.5, guidance_score=0.5, tone=ManagementTone.confident)
        with_risk = make_analysis(
            sentiment_score=0.5,
            guidance_score=0.5,
            tone=ManagementTone.confident,
            risk_flags=[RiskFlag(category="R", severity=0.8, description="r")],
        )
        assert with_risk.composite_alpha_score < no_risk.composite_alpha_score


# ---------------------------------------------------------------------------
# PriceWindow return tests
# ---------------------------------------------------------------------------

class TestPriceWindow:
    def test_raw_return_positive(self):
        pw = make_price_window(base_price=100.0, pct_change=0.05)
        ret = pw.raw_return(5)
        assert ret is not None
        assert abs(ret - 0.05) < 1e-9

    def test_raw_return_negative(self):
        pw = make_price_window(base_price=100.0, pct_change=-0.03)
        ret = pw.raw_return(5)
        assert ret is not None
        assert abs(ret - (-0.03)) < 1e-9

    def test_excess_return(self):
        pw = make_price_window(base_price=100.0, pct_change=0.05, bench_pct=0.02)
        excess = pw.excess_return(5)
        assert excess is not None
        assert abs(excess - 0.03) < 1e-9

    def test_missing_horizon_returns_none(self):
        pw = PriceWindow(
            ticker="TEST",
            event_date=date(2024, 5, 1),
            price_t_minus_1=100.0,
            bench_t_minus_1=400.0,
            # All T+ fields default to None
        )
        assert pw.raw_return(5) is None
        assert pw.excess_return(5) is None


# ---------------------------------------------------------------------------
# Signal generation tests
# ---------------------------------------------------------------------------

class TestSignalGeneration:
    def _make_scenario(self, score_sentiment, score_guidance, tone):
        """Create analysis + price window pair."""
        a = make_analysis(
            sentiment_score=score_sentiment,
            guidance_score=score_guidance,
            tone=tone,
        )
        pw = make_price_window(ticker=a.ticker, pct_change=0.03)
        return a, pw

    def test_long_signal_above_threshold(self):
        a, pw = self._make_scenario(0.8, 0.7, ManagementTone.confident)
        assert a.composite_alpha_score > 0.15
        params = StrategyParams(long_threshold=0.15, short_threshold=-0.15)
        signals = generate_signals([a], {("TEST", date(2024, 5, 1)): pw}, params)
        assert len(signals) == 1
        assert signals[0].direction == "long"

    def test_short_signal_below_threshold(self):
        a, pw = self._make_scenario(-0.8, -0.7, ManagementTone.evasive)
        assert a.composite_alpha_score < -0.15
        params = StrategyParams(long_threshold=0.15, short_threshold=-0.15)
        signals = generate_signals([a], {("TEST", date(2024, 5, 1)): pw}, params)
        assert len(signals) == 1
        assert signals[0].direction == "short"

    def test_no_signal_in_dead_zone(self):
        a = make_analysis(sentiment_score=0.1, guidance_score=0.0, tone=ManagementTone.cautious)
        assert abs(a.composite_alpha_score) < 0.15
        pw = make_price_window(ticker=a.ticker)
        params = StrategyParams(long_threshold=0.15, short_threshold=-0.15)
        signals = generate_signals([a], {("TEST", date(2024, 5, 1)): pw}, params)
        assert len(signals) == 0

    def test_no_signal_without_price_data(self):
        a = make_analysis(sentiment_score=0.8, guidance_score=0.7, tone=ManagementTone.confident)
        params = StrategyParams()
        signals = generate_signals([a], {}, params)
        assert len(signals) == 0


# ---------------------------------------------------------------------------
# Backtest engine tests
# ---------------------------------------------------------------------------

class TestBacktestEngine:
    def _make_winning_signals(self, n: int = 10) -> list[TradeSignal]:
        """Create n signals that all have positive (but varying) returns."""
        signals = []
        for i in range(n):
            ret = 0.03 + i * 0.005  # 3% to 7.5%, all positive but varied
            s = TradeSignal(
                ticker="WIN",
                signal_date=date(2024, 1, 1 + i),
                direction="long",
                alpha_score=0.3 + i * 0.01,
                entry_price=100.0,
                exit_price=100.0 * (1 + ret),
                holding_period_days=5,
            )
            s._computed_return = ret  # type: ignore[attr-defined]
            signals.append(s)
        return signals

    def test_all_winners_positive_metrics(self):
        signals = self._make_winning_signals(10)
        result = run_backtest(signals, StrategyParams())
        assert result is not None
        assert result.hit_rate == 1.0
        assert result.avg_return > 0
        assert result.sharpe_ratio > 0
        assert result.cumulative_return > 0

    def test_empty_signals_returns_none(self):
        result = run_backtest([], StrategyParams())
        assert result is None

    def test_max_drawdown_non_positive(self):
        signals = self._make_winning_signals(5)
        # Add a loser
        loser = TradeSignal(
            ticker="LOSE",
            signal_date=date(2024, 2, 1),
            direction="long",
            alpha_score=0.2,
            entry_price=100.0,
            exit_price=90.0,
            holding_period_days=5,
        )
        loser._computed_return = -0.10  # type: ignore[attr-defined]
        signals.append(loser)
        result = run_backtest(signals, StrategyParams())
        assert result is not None
        assert result.max_drawdown <= 0

    def test_compute_max_drawdown_simple(self):
        # Up 10%, down 20%, up 5%
        returns = [0.10, -0.20, 0.05]
        dd = _compute_max_drawdown(returns)
        assert dd < 0
        # After +10%: equity=1.1, peak=1.1
        # After -20%: equity=0.88, peak=1.1, dd = (0.88-1.1)/1.1 = -0.2
        assert abs(dd - (-0.2)) < 1e-9

    def test_compute_max_drawdown_empty(self):
        assert _compute_max_drawdown([]) == 0.0
