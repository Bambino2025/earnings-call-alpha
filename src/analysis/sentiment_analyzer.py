"""AI-powered earnings call analysis using Claude.

This is the core intelligence layer of the pipeline. It takes raw earnings call
transcripts and produces structured, actionable trading signals via a single-pass
Claude analysis.

Design decisions:

- **Single-pass analysis**: Rather than chaining multiple LLM calls (one for sentiment,
  one for guidance, etc.), we use a single comprehensive prompt. This preserves cross-
  reference context — e.g., bullish guidance coupled with evasive tone on margin questions
  is a signal that separate passes would miss. It also halves latency and cost.

- **JSON-mode output**: We instruct Claude to return raw JSON matching our Pydantic schema
  exactly. This eliminates brittle regex parsing of prose and lets us validate the full
  response structurally. The schema acts as both the output contract and documentation.

- **Chunked input**: Earnings transcripts can exceed 50k words. We preserve the first 60%
  (prepared remarks contain the densest guidance signal) and the last 25% (Q&A reveals
  what management is uncomfortable discussing — evasive answers, repeated "we'll get back
  to you", pivots away from margin questions). The sacrificed middle 15% is typically
  boilerplate operator instructions and transition language.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

import anthropic
from rich.console import Console
from tenacity import retry, stop_after_attempt, wait_exponential

from src.models.schemas import (
    EarningsAnalysis,
    EarningsTranscript,
    GuidanceAnalysis,
    GuidanceDirection,
    ManagementTone,
    RiskFlag,
    SentimentRating,
    TopicSentiment,
)
from src.utils.config import get_config

console = Console()

# ---------------------------------------------------------------------------
# Prompt Engineering
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are a senior equity research analyst at a top-tier investment bank with 15+ years \
of experience covering public equities. You specialize in extracting actionable trading \
signals from earnings call transcripts. Your analysis is known for being:

1. **Precise**: You cite specific numbers, percentages, and direct quotes. Never \
paraphrase when the exact language matters — management's word choice is signal.

2. **Balanced**: You surface both bullish and bearish signals with equal rigor. \
Confirmation bias is the enemy of alpha. If guidance was raised but margins compressed, \
both matter.

3. **Actionable**: Every observation connects to a trade thesis. "Revenue grew 12%" is \
a fact; "Revenue accelerated 400bps vs. prior quarter despite macro headwinds, suggesting \
durable share gains" is analysis.

4. **Skeptical**: You flag evasive management behavior — non-answers to direct questions, \
pivots away from margin or churn topics, conspicuous omissions of previously-discussed \
metrics. What management *doesn't* say is often more informative than what they do.

You respond with only valid JSON. No markdown, no commentary, no code fences.\
"""

ANALYSIS_PROMPT_TEMPLATE = """\
Analyze the following earnings call transcript for {company} ({ticker}), {quarter}.

Return a single JSON object with exactly these fields:

{{
  "ticker": "{ticker}",
  "fiscal_quarter": "{quarter}",
  "analysis_timestamp": "<current ISO timestamp>",

  "overall_sentiment": "<very_bearish|bearish|neutral|bullish|very_bullish>",
  "sentiment_score": <float in [-1.0, 1.0]>,

  "topic_sentiments": [
    {{
      "topic": "<topic name>",
      "sentiment": "<very_bearish|bearish|neutral|bullish|very_bullish>",
      "confidence": <float 0-1>,
      "key_quotes": ["<up to 3 direct quotes from the transcript>"],
      "reasoning": "<1-2 sentence rationale>"
    }}
  ],

  "guidance_items": [
    {{
      "metric": "<specific metric name, e.g. 'FY25 Revenue'>",
      "direction": "<raised|maintained|lowered|withdrawn|not_provided>",
      "prior_value": "<previous guidance or null>",
      "new_value": "<updated guidance or null>",
      "commentary": "<context and caveats>"
    }}
  ],
  "guidance_score": <float in [-1.0, 1.0]: net guidance direction>,

  "management_tone": "<confident|cautious|defensive|evasive|transparent>",
  "tone_confidence": <float 0-1>,
  "tone_reasoning": "<explain what specific language patterns or behaviors drove this assessment>",

  "risk_flags": [
    {{
      "category": "<risk category>",
      "severity": <float 0-1>,
      "description": "<concise description>",
      "evidence": ["<supporting quotes>"]
    }}
  ],

  "executive_summary": "<2-3 sentences. Lead with the SINGLE most important takeaway \
for a portfolio manager deciding whether to go long or short. Then cover the key tension \
or risk. Be specific — cite numbers.>"
}}

Requirements:
- topic_sentiments: Cover 4-8 of the most material themes discussed. Prioritize revenue \
growth, margins/profitability, forward guidance, competitive position, capital allocation, \
and any segment that received unusual attention from analysts.
- guidance_items: Capture EVERY forward-looking metric mentioned — revenue, EPS, margins, \
capex, headcount, segment-level guidance. If management guided on it, include it.
- guidance_score: +1.0 = all guidance meaningfully raised; -1.0 = all guidance cut. Weight \
by materiality — a revenue guidance raise matters more than a one-time tax benefit.
- risk_flags: Only flag 0-5 GENUINE concerns. These should be things that could materially \
impact the stock: accounting red flags, key customer concentration, regulatory exposure, \
management turnover, conspicuous metric omissions. Do not flag generic macro risks.
- management_tone: Pay close attention to the Q&A section. How did management handle tough \
questions? Did they give direct answers or pivot? Did they volunteer negative information \
(transparent) or only surface it when pressed (defensive)?
- sentiment_score: This should be your honest probabilistic assessment of how the market \
will react to this call over the next 5-21 trading days, not a summary of whether the \
quarter was "good" or "bad". A good quarter with lowered guidance is bearish.

TRANSCRIPT:
{transcript_text}\
"""

# ---------------------------------------------------------------------------
# Transcript Preprocessing
# ---------------------------------------------------------------------------

# Target ~120k characters to leave room for prompts within Claude's context window
_MAX_TRANSCRIPT_CHARS = 120_000
_PREPARED_REMARKS_RATIO = 0.60
_QA_RATIO = 0.25
_TRUNCATION_MARKER = (
    "\n\n[… TRANSCRIPT TRUNCATED — middle section removed to fit context window. "
    "Prepared remarks (above) and Q&A (below) are preserved in full. …]\n\n"
)


def preprocess_transcript(text: str, max_chars: int = _MAX_TRANSCRIPT_CHARS) -> str:
    """Intelligently truncate a transcript to fit the model context window.

    Preserves the first 60% (prepared remarks with the densest guidance signal)
    and the last 25% (Q&A that reveals management discomfort), sacrificing the
    middle section which is typically operator instructions and transitions.

    Args:
        text: Raw transcript text.
        max_chars: Maximum character count for the output.

    Returns:
        Truncated transcript with a marker indicating removed content.
    """
    if len(text) <= max_chars:
        return text

    usable = max_chars - len(_TRUNCATION_MARKER)
    head_chars = int(usable * _PREPARED_REMARKS_RATIO)
    tail_chars = int(usable * _QA_RATIO)

    head = text[:head_chars]
    tail = text[-tail_chars:]

    # Try to break at sentence boundaries
    last_period = head.rfind(". ")
    if last_period > head_chars * 0.9:
        head = head[: last_period + 1]

    first_period = tail.find(". ")
    if first_period != -1 and first_period < tail_chars * 0.1:
        tail = tail[first_period + 2 :]

    return head + _TRUNCATION_MARKER + tail


# ---------------------------------------------------------------------------
# Claude API Call
# ---------------------------------------------------------------------------

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=2, min=2, max=30),
    reraise=True,
)
def _call_claude(system: str, user_prompt: str) -> str:
    """Send a prompt to Claude and return the raw text response.

    Retries up to 3 times with exponential backoff (2s → 4s → 8s, capped at 30s)
    on transient API errors (rate limits, server errors).
    """
    cfg = get_config()
    client = anthropic.Anthropic(api_key=cfg.anthropic_api_key)

    message = client.messages.create(
        model=cfg.claude_model,
        max_tokens=8192,
        system=system,
        messages=[{"role": "user", "content": user_prompt}],
        temperature=0.2,
    )

    return message.content[0].text


# ---------------------------------------------------------------------------
# Response Parsing
# ---------------------------------------------------------------------------

def _parse_analysis_response(raw: str, ticker: str, quarter: str) -> EarningsAnalysis:
    """Parse Claude's JSON response into a validated EarningsAnalysis model.

    Handles common issues: markdown code fences, enum string normalization,
    missing optional fields.
    """
    # Strip markdown code fences if present
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    data = json.loads(cleaned)

    # Ensure required fields
    data.setdefault("ticker", ticker)
    data.setdefault("fiscal_quarter", quarter)
    if "analysis_timestamp" not in data or not data["analysis_timestamp"]:
        data["analysis_timestamp"] = datetime.now().isoformat()

    # Normalize enum values (Claude may use different casing)
    if "overall_sentiment" in data:
        data["overall_sentiment"] = data["overall_sentiment"].lower().replace(" ", "_")
    if "management_tone" in data:
        data["management_tone"] = data["management_tone"].lower().replace(" ", "_")

    # Normalize nested enums
    for topic in data.get("topic_sentiments", []):
        if "sentiment" in topic:
            topic["sentiment"] = topic["sentiment"].lower().replace(" ", "_")
    for item in data.get("guidance_items", []):
        if "direction" in item:
            item["direction"] = item["direction"].lower().replace(" ", "_")

    return EarningsAnalysis.model_validate(data)


# ---------------------------------------------------------------------------
# Cache Helpers
# ---------------------------------------------------------------------------

def _analysis_cache_path(ticker: str, fiscal_quarter: str) -> Path:
    """Return the cache file path for an analysis result."""
    cfg = get_config()
    safe_name = f"{ticker.upper()}_{fiscal_quarter.replace(' ', '_')}_analysis.json"
    return cfg.data_dir / "analyses" / safe_name


# ---------------------------------------------------------------------------
# Main Entry Points
# ---------------------------------------------------------------------------

def analyze_transcript(
    transcript: EarningsTranscript,
    cache: bool = True,
) -> EarningsAnalysis:
    """Analyze a single earnings call transcript using Claude.

    This is the primary entry point for the analysis pipeline. It:
    1. Checks the disk cache for a prior analysis of this transcript
    2. Preprocesses the transcript text (intelligent truncation)
    3. Sends the analysis prompt to Claude
    4. Parses and validates the structured JSON response
    5. Logs key scores and caches the result

    Args:
        transcript: The earnings transcript to analyze.
        cache: Whether to use disk caching (default True).

    Returns:
        A fully populated EarningsAnalysis with composite alpha score.
    """
    ticker = transcript.ticker.upper()
    quarter = transcript.fiscal_quarter
    cache_path = _analysis_cache_path(ticker, quarter)

    # Check cache
    if cache and cache_path.exists():
        console.log(f"[dim]Analysis cache hit: {cache_path.name}[/]")
        cached = json.loads(cache_path.read_text())
        return EarningsAnalysis.model_validate(cached)

    console.log(f"[bold cyan]Analyzing {ticker} {quarter}…[/]")

    # Preprocess
    processed_text = preprocess_transcript(transcript.raw_text)
    console.log(
        f"  Transcript: {transcript.word_count:,} words → "
        f"{len(processed_text):,} chars after preprocessing"
    )

    # Build prompt
    user_prompt = ANALYSIS_PROMPT_TEMPLATE.format(
        company=transcript.company_name,
        ticker=ticker,
        quarter=quarter,
        transcript_text=processed_text,
    )

    # Call Claude
    raw_response = _call_claude(SYSTEM_PROMPT, user_prompt)

    # Parse response
    analysis = _parse_analysis_response(raw_response, ticker, quarter)

    # Log results
    console.log(f"  [bold]Sentiment:[/] {analysis.overall_sentiment.value} ({analysis.sentiment_score:+.2f})")
    console.log(f"  [bold]Guidance:[/]  {analysis.guidance_score:+.2f}")
    console.log(f"  [bold]Tone:[/]      {analysis.management_tone.value} ({analysis.tone_confidence:.0%})")
    console.log(f"  [bold]Risks:[/]     {len(analysis.risk_flags)} flagged")
    console.log(f"  [bold green]Alpha Score:[/] {analysis.composite_alpha_score:+.4f}")

    # Cache result
    if cache:
        cache_path.write_text(analysis.model_dump_json(indent=2))
        console.log(f"  [dim]Cached → {cache_path.name}[/]")

    return analysis


def analyze_batch(
    transcripts: list[EarningsTranscript],
    cache: bool = True,
) -> list[EarningsAnalysis]:
    """Analyze multiple transcripts sequentially with progress logging.

    Failed analyses are logged and skipped — the pipeline continues processing
    remaining transcripts. This is intentional: one bad filing shouldn't block
    analysis of an entire earnings season.

    Args:
        transcripts: List of transcripts to analyze.
        cache: Whether to use disk caching.

    Returns:
        List of successful analyses (may be shorter than input list).
    """
    results: list[EarningsAnalysis] = []
    total = len(transcripts)

    console.rule(f"[bold]Batch Analysis: {total} transcripts")

    for i, transcript in enumerate(transcripts, 1):
        console.log(f"\n[bold]({i}/{total})[/] {transcript.ticker} {transcript.fiscal_quarter}")
        try:
            analysis = analyze_transcript(transcript, cache=cache)
            results.append(analysis)
        except json.JSONDecodeError as e:
            console.log(f"  [red]Failed to parse Claude response: {e}[/]")
        except anthropic.APIError as e:
            console.log(f"  [red]Claude API error: {e}[/]")
        except Exception as e:
            console.log(f"  [red]Unexpected error: {type(e).__name__}: {e}[/]")

    succeeded = len(results)
    failed = total - succeeded
    console.rule(f"[bold]Batch complete: {succeeded} succeeded, {failed} failed")

    return results
