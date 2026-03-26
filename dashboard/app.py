"""Streamlit dashboard for exploring earnings call alpha analysis results."""

from __future__ import annotations

import json
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Ensure project root is on the path so src imports work
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.analysis.signal_extractor import analyses_to_dataframe, run_pipeline
from src.backtest.engine import StrategyParams
from src.models.schemas import BacktestResult, EarningsAnalysis, TradeSignal

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Earnings Call Alpha",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

PLOTLY_TEMPLATE = "plotly_dark"

# ---------------------------------------------------------------------------
# Session state helpers
# ---------------------------------------------------------------------------


def _store_results(
    analyses: list[EarningsAnalysis],
    signals: list[TradeSignal],
    result: BacktestResult | None,
) -> None:
    st.session_state["analyses"] = analyses
    st.session_state["signals"] = signals
    st.session_state["backtest"] = result


def _has_results() -> bool:
    return "analyses" in st.session_state and len(st.session_state["analyses"]) > 0


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("Earnings Call Alpha")
    mode = st.radio("Data source", ["Run Live Analysis", "Upload Results JSON"])

    if mode == "Run Live Analysis":
        st.subheader("Parameters")
        tickers_input = st.text_input(
            "Tickers (comma-separated)", value="AAPL, MSFT", help="e.g. AAPL, MSFT, GOOG"
        )
        col1, col2 = st.columns(2)
        with col1:
            start_date = st.date_input("Start date", value=date.today() - timedelta(days=365))
        with col2:
            end_date = st.date_input("End date", value=date.today())
        holding_period = st.selectbox("Holding period (days)", [1, 2, 5, 10, 21], index=2)
        threshold = st.slider("Alpha threshold", 0.05, 0.50, 0.15, 0.05)

        if st.button("Run Analysis", type="primary", use_container_width=True):
            tickers = [t.strip().upper() for t in tickers_input.split(",") if t.strip()]
            if not tickers:
                st.error("Enter at least one ticker.")
            else:
                params = StrategyParams(
                    long_threshold=threshold,
                    short_threshold=-threshold,
                    holding_period=holding_period,
                )
                with st.spinner("Running pipeline — this may take a few minutes…"):
                    analyses, signals, result = run_pipeline(
                        tickers=tickers,
                        start_date=start_date,
                        end_date=end_date,
                        params=params,
                    )
                    _store_results(analyses, signals, result)

    else:
        uploaded = st.file_uploader("Upload results JSON", type=["json"])
        if uploaded is not None:
            data = json.loads(uploaded.read())
            analyses = [EarningsAnalysis.model_validate(a) for a in data.get("analyses", [])]
            signals = [TradeSignal.model_validate(s) for s in data.get("signals", [])]
            result = (
                BacktestResult.model_validate(data["backtest"])
                if data.get("backtest")
                else None
            )
            _store_results(analyses, signals, result)
            st.success(f"Loaded {len(analyses)} analyses.")


# ---------------------------------------------------------------------------
# Main area — no results yet
# ---------------------------------------------------------------------------

if not _has_results():
    st.header("Earnings Call Alpha Analyzer")
    st.markdown(
        "Analyze earnings call transcripts with AI and backtest a long/short alpha strategy."
    )
    st.info("Use the sidebar to run a live analysis or upload a saved results JSON file.")

    st.subheader("Pipeline Architecture")
    st.code(
        """
    ┌─────────────┐     ┌──────────────┐     ┌───────────────┐     ┌────────────┐
    │  SEC EDGAR   │────▶│   Claude AI   │────▶│  Market Data  │────▶│  Backtest  │
    │  Transcripts │     │   Analysis    │     │  yfinance     │     │  Engine    │
    └─────────────┘     └──────────────┘     └───────────────┘     └────────────┘
          │                    │                     │                     │
          ▼                    ▼                     ▼                     ▼
     8-K / 10-Q          Sentiment            Price Windows          Hit Rate
     10-K filings        Guidance             T-1 to T+21           Sharpe
     Text extraction     Tone / Risk          Excess Returns        Drawdown
                         Alpha Score                                Rank IC
    """,
        language=None,
    )
    st.stop()


# ---------------------------------------------------------------------------
# Results available — render dashboard
# ---------------------------------------------------------------------------

analyses: list[EarningsAnalysis] = st.session_state["analyses"]
signals: list[TradeSignal] = st.session_state["signals"]
backtest: BacktestResult | None = st.session_state.get("backtest")
df = analyses_to_dataframe(analyses)

# ---------------------------------------------------------------------------
# KPI cards
# ---------------------------------------------------------------------------

st.header("Dashboard")

k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Total Signals", len(signals))
k2.metric("Hit Rate", f"{backtest.hit_rate:.1%}" if backtest else "N/A")
k3.metric("Sharpe Ratio", f"{backtest.sharpe_ratio:+.2f}" if backtest else "N/A")
k4.metric("Avg Return", f"{backtest.avg_return:+.2%}" if backtest else "N/A")
k5.metric("Cumulative Return", f"{backtest.cumulative_return:+.2%}" if backtest else "N/A")
k6.metric(
    "Rank IC",
    f"{backtest.rank_information_coefficient:+.4f}"
    if backtest and backtest.rank_information_coefficient is not None
    else "N/A",
)

st.divider()

# ---------------------------------------------------------------------------
# Row 1: Alpha distribution + Sentiment by ticker
# ---------------------------------------------------------------------------

col_left, col_right = st.columns(2)

with col_left:
    st.subheader("Alpha Score Distribution")
    fig_hist = px.histogram(
        df,
        x="composite_alpha_score",
        nbins=20,
        color_discrete_sequence=["#636EFA"],
        template=PLOTLY_TEMPLATE,
        labels={"composite_alpha_score": "Composite Alpha Score"},
    )
    fig_hist.add_vline(x=0, line_dash="dash", line_color="white", opacity=0.5)
    fig_hist.update_layout(showlegend=False, margin=dict(t=10, b=40))
    st.plotly_chart(fig_hist, use_container_width=True)

with col_right:
    st.subheader("Sentiment Score by Ticker")
    df_sorted = df.sort_values("sentiment_score")
    fig_bar = px.bar(
        df_sorted,
        y="ticker",
        x="sentiment_score",
        orientation="h",
        color="sentiment_score",
        color_continuous_scale=["#EF553B", "#FECB52", "#00CC96"],
        template=PLOTLY_TEMPLATE,
        labels={"sentiment_score": "Sentiment Score", "ticker": ""},
    )
    fig_bar.update_layout(coloraxis_showscale=False, margin=dict(t=10, b=40))
    st.plotly_chart(fig_bar, use_container_width=True)

# ---------------------------------------------------------------------------
# Row 2: Alpha heatmap
# ---------------------------------------------------------------------------

st.subheader("Alpha Score Heatmap: Ticker × Quarter")

pivot = df.pivot_table(
    index="ticker", columns="fiscal_quarter", values="composite_alpha_score", aggfunc="first"
)
# Sort columns chronologically
quarter_order = sorted(pivot.columns, key=lambda q: (int(q.split()[1]), int(q[1])))
pivot = pivot.reindex(columns=[c for c in quarter_order if c in pivot.columns])

fig_heat = go.Figure(
    data=go.Heatmap(
        z=pivot.values,
        x=list(pivot.columns),
        y=list(pivot.index),
        colorscale=[[0, "#EF553B"], [0.5, "#FECB52"], [1, "#00CC96"]],
        zmid=0,
        text=np.where(pd.isna(pivot.values), "", np.round(pivot.values, 3).astype(str)),
        texttemplate="%{text}",
        hovertemplate="Ticker: %{y}<br>Quarter: %{x}<br>Alpha: %{z:.4f}<extra></extra>",
    )
)
fig_heat.update_layout(template=PLOTLY_TEMPLATE, margin=dict(t=10, b=40), height=350)
st.plotly_chart(fig_heat, use_container_width=True)

# ---------------------------------------------------------------------------
# Row 3: Radar chart — latest analysis per ticker
# ---------------------------------------------------------------------------

st.subheader("Multi-Dimension Comparison (Latest per Ticker)")

_TONE_NORM = {
    "confident": 1.0,
    "transparent": 0.75,
    "cautious": 0.4,
    "defensive": 0.2,
    "evasive": 0.05,
}

# Pick the latest analysis per ticker
latest: dict[str, EarningsAnalysis] = {}
for a in analyses:
    if a.ticker not in latest:
        latest[a.ticker] = a

fig_radar = go.Figure()
categories = ["Sentiment", "Guidance", "Tone Confidence", "Safety (1-Risk)"]

for ticker, a in latest.items():
    sentiment_norm = (a.sentiment_score + 1) / 2  # [-1,1] → [0,1]
    guidance_norm = (a.guidance_score + 1) / 2
    tone_norm = _TONE_NORM.get(a.management_tone.value, 0.5)
    risk_severity = (
        sum(r.severity for r in a.risk_flags) / len(a.risk_flags) if a.risk_flags else 0.0
    )
    safety_norm = 1.0 - risk_severity

    values = [sentiment_norm, guidance_norm, tone_norm, safety_norm]
    fig_radar.add_trace(
        go.Scatterpolar(r=values + [values[0]], theta=categories + [categories[0]], name=ticker)
    )

fig_radar.update_layout(
    polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
    template=PLOTLY_TEMPLATE,
    margin=dict(t=30, b=30),
    height=420,
)
st.plotly_chart(fig_radar, use_container_width=True)

# ---------------------------------------------------------------------------
# Row 4: Expandable analysis cards
# ---------------------------------------------------------------------------

st.subheader("Individual Analyses")

sorted_analyses = sorted(analyses, key=lambda a: a.composite_alpha_score, reverse=True)

for a in sorted_analyses:
    score = a.composite_alpha_score
    if score > 0.1:
        indicator = "🟢"
    elif score < -0.1:
        indicator = "🔴"
    else:
        indicator = "🟡"

    label = f"{indicator} {a.ticker} — {a.fiscal_quarter} | Alpha: {score:+.4f}"
    with st.expander(label):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Sentiment", f"{a.sentiment_score:+.2f}", a.overall_sentiment.value)
        c2.metric("Guidance", f"{a.guidance_score:+.2f}")
        c3.metric("Tone", a.management_tone.value, f"{a.tone_confidence:.0%} confidence")
        c4.metric("Risk Flags", len(a.risk_flags))
        st.markdown(f"**Executive Summary:** {a.executive_summary}")

        if a.topic_sentiments:
            st.markdown("**Topic Sentiments:**")
            for ts in a.topic_sentiments:
                st.markdown(
                    f"- **{ts.topic}**: {ts.sentiment.value} "
                    f"({ts.confidence:.0%} confidence) — {ts.reasoning}"
                )

# ---------------------------------------------------------------------------
# Row 5: Raw data table
# ---------------------------------------------------------------------------

with st.expander("Raw Data Table"):
    st.dataframe(df, use_container_width=True, hide_index=True)
