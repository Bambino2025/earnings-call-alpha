"""Tests for the sentiment analyzer: response parsing and transcript preprocessing."""

from __future__ import annotations

import json

import pytest

from src.analysis.sentiment_analyzer import (
    _TRUNCATION_MARKER,
    _parse_analysis_response,
    preprocess_transcript,
)
from src.models.schemas import (
    GuidanceDirection,
    ManagementTone,
    SentimentRating,
)


# ---------------------------------------------------------------------------
# Response parsing tests
# ---------------------------------------------------------------------------

def _mock_claude_response() -> str:
    """Return a realistic JSON string matching Claude's expected output."""
    return json.dumps({
        "ticker": "AAPL",
        "fiscal_quarter": "Q1 2024",
        "analysis_timestamp": "2024-05-01T12:00:00",
        "overall_sentiment": "bullish",
        "sentiment_score": 0.65,
        "topic_sentiments": [
            {
                "topic": "Revenue Growth",
                "sentiment": "very_bullish",
                "confidence": 0.9,
                "key_quotes": ["Revenue grew 12% year-over-year"],
                "reasoning": "Strong top-line acceleration",
            },
            {
                "topic": "Gross Margin",
                "sentiment": "neutral",
                "confidence": 0.7,
                "key_quotes": [],
                "reasoning": "Margins flat vs expectations",
            },
        ],
        "guidance_items": [
            {
                "metric": "FY25 Revenue",
                "direction": "raised",
                "prior_value": "$380-385B",
                "new_value": "$390-395B",
                "commentary": "Raised on services strength",
            },
        ],
        "guidance_score": 0.6,
        "management_tone": "confident",
        "tone_confidence": 0.85,
        "tone_reasoning": "CEO gave direct answers with specific numbers",
        "risk_flags": [
            {
                "category": "Regulatory",
                "severity": 0.4,
                "description": "EU DMA compliance costs",
                "evidence": ["management acknowledged ongoing regulatory headwinds"],
            },
        ],
        "executive_summary": "Apple delivered a strong quarter with revenue guidance raised on services momentum.",
    })


class TestParseAnalysisResponse:
    def test_parses_valid_json(self):
        raw = _mock_claude_response()
        analysis = _parse_analysis_response(raw, "AAPL", "Q1 2024")

        assert analysis.ticker == "AAPL"
        assert analysis.fiscal_quarter == "Q1 2024"
        assert analysis.overall_sentiment == SentimentRating.bullish
        assert analysis.sentiment_score == 0.65
        assert analysis.guidance_score == 0.6
        assert analysis.management_tone == ManagementTone.confident
        assert analysis.tone_confidence == 0.85

    def test_topic_sentiments_parsed(self):
        analysis = _parse_analysis_response(_mock_claude_response(), "AAPL", "Q1 2024")
        assert len(analysis.topic_sentiments) == 2
        assert analysis.topic_sentiments[0].topic == "Revenue Growth"
        assert analysis.topic_sentiments[0].sentiment == SentimentRating.very_bullish

    def test_guidance_items_parsed(self):
        analysis = _parse_analysis_response(_mock_claude_response(), "AAPL", "Q1 2024")
        assert len(analysis.guidance_items) == 1
        assert analysis.guidance_items[0].direction == GuidanceDirection.raised

    def test_risk_flags_parsed(self):
        analysis = _parse_analysis_response(_mock_claude_response(), "AAPL", "Q1 2024")
        assert len(analysis.risk_flags) == 1
        assert analysis.risk_flags[0].severity == 0.4

    def test_strips_markdown_fences(self):
        raw = "```json\n" + _mock_claude_response() + "\n```"
        analysis = _parse_analysis_response(raw, "AAPL", "Q1 2024")
        assert analysis.ticker == "AAPL"

    def test_handles_missing_timestamp(self):
        data = json.loads(_mock_claude_response())
        del data["analysis_timestamp"]
        raw = json.dumps(data)
        analysis = _parse_analysis_response(raw, "AAPL", "Q1 2024")
        assert analysis.analysis_timestamp is not None

    def test_handles_empty_lists(self):
        data = json.loads(_mock_claude_response())
        data["topic_sentiments"] = []
        data["guidance_items"] = []
        data["risk_flags"] = []
        raw = json.dumps(data)
        analysis = _parse_analysis_response(raw, "AAPL", "Q1 2024")
        assert analysis.topic_sentiments == []
        assert analysis.guidance_items == []
        assert analysis.risk_flags == []

    def test_normalises_enum_casing(self):
        data = json.loads(_mock_claude_response())
        data["overall_sentiment"] = "Very Bullish"
        data["management_tone"] = "Confident"
        data["topic_sentiments"][0]["sentiment"] = "Very Bullish"
        data["guidance_items"][0]["direction"] = "Raised"
        raw = json.dumps(data)
        analysis = _parse_analysis_response(raw, "AAPL", "Q1 2024")
        assert analysis.overall_sentiment == SentimentRating.very_bullish
        assert analysis.management_tone == ManagementTone.confident

    def test_invalid_json_raises(self):
        with pytest.raises(json.JSONDecodeError):
            _parse_analysis_response("not json at all", "AAPL", "Q1 2024")

    def test_composite_score_computed(self):
        analysis = _parse_analysis_response(_mock_claude_response(), "AAPL", "Q1 2024")
        # bullish inputs → positive alpha score
        assert analysis.composite_alpha_score > 0


# ---------------------------------------------------------------------------
# Transcript preprocessor tests
# ---------------------------------------------------------------------------

class TestPreprocessTranscript:
    def test_short_text_unchanged(self):
        text = "This is a short transcript."
        assert preprocess_transcript(text, max_chars=1000) == text

    def test_exact_limit_unchanged(self):
        text = "a" * 500
        assert preprocess_transcript(text, max_chars=500) == text

    def test_long_text_truncated_with_marker(self):
        text = "A" * 10_000
        result = preprocess_transcript(text, max_chars=1000)
        assert len(result) <= 1000
        assert _TRUNCATION_MARKER in result

    def test_preserves_head_and_tail(self):
        # Build text with identifiable head and tail
        head_content = "HEAD " * 500  # 2500 chars
        middle_content = "MID " * 5000  # 20000 chars
        tail_content = "TAIL " * 500  # 2500 chars
        text = head_content + middle_content + tail_content

        result = preprocess_transcript(text, max_chars=5000)
        assert result.startswith("HEAD")
        assert result.rstrip().endswith("TAIL") or "TAIL" in result.split(_TRUNCATION_MARKER)[-1]

    def test_head_larger_than_tail(self):
        text = "x" * 10_000
        result = preprocess_transcript(text, max_chars=2000)
        parts = result.split(_TRUNCATION_MARKER)
        assert len(parts) == 2
        # Head should be ~60% of usable space, tail ~25%
        head_len = len(parts[0])
        tail_len = len(parts[1])
        assert head_len > tail_len
