"""SEC EDGAR integration for fetching earnings-related filings and extracting text."""

from __future__ import annotations

import json
import re
import time
from datetime import date, datetime
from pathlib import Path
from typing import Optional

import httpx
from rich.console import Console

from src.models.schemas import EarningsTranscript, FilingMetadata
from src.utils.config import get_config

console = Console()

# SEC rate limit: 10 req/s → minimum 100ms between requests
_MIN_REQUEST_INTERVAL = 0.1
_last_request_time: float = 0.0

# Module-level CIK cache: populated once from SEC's ticker JSON
_cik_map: dict[str, str] = {}

_MAX_TEXT_LENGTH = 100_000


def _throttle() -> None:
    """Enforce SEC EDGAR's 10 requests/second fair-use rate limit."""
    global _last_request_time
    elapsed = time.monotonic() - _last_request_time
    if elapsed < _MIN_REQUEST_INTERVAL:
        time.sleep(_MIN_REQUEST_INTERVAL - elapsed)
    _last_request_time = time.monotonic()


def _get_headers() -> dict[str, str]:
    """Return HTTP headers with the required SEC User-Agent."""
    cfg = get_config()
    return {
        "User-Agent": cfg.sec_user_agent,
        "Accept-Encoding": "gzip, deflate",
    }


# ---------------------------------------------------------------------------
# CIK Resolution
# ---------------------------------------------------------------------------

def resolve_cik(ticker: str) -> str:
    """Convert a stock ticker to a zero-padded SEC CIK number.

    Results are cached in memory after the first call fetches the full
    ticker→CIK mapping from SEC.

    Raises:
        ValueError: If the ticker is not found in SEC's registry.
    """
    global _cik_map
    ticker_upper = ticker.upper()

    if not _cik_map:
        console.log("[bold blue]Fetching SEC ticker→CIK mapping…[/]")
        _throttle()
        resp = httpx.get(
            "https://www.sec.gov/files/company_tickers.json",
            headers=_get_headers(),
            timeout=30.0,
        )
        resp.raise_for_status()
        data = resp.json()
        for entry in data.values():
            t = str(entry["ticker"]).upper()
            cik = str(entry["cik_str"]).zfill(10)
            _cik_map[t] = cik
        console.log(f"  Loaded {len(_cik_map)} ticker mappings")

    if ticker_upper not in _cik_map:
        raise ValueError(f"Ticker '{ticker_upper}' not found in SEC company_tickers.json")

    return _cik_map[ticker_upper]


# ---------------------------------------------------------------------------
# Filing Search
# ---------------------------------------------------------------------------

def search_earnings_filings(
    ticker: str,
    start_date: date,
    end_date: date,
    max_results: int = 20,
) -> list[FilingMetadata]:
    """Search EDGAR EFTS for earnings-related 8-K, 10-Q, and 10-K filings.

    Uses the full-text search API at efts.sec.gov to find filings that contain
    earnings-related language within the given date range.
    """
    cik = resolve_cik(ticker)
    filing_types = ["8-K", "10-Q", "10-K"]
    all_filings: list[FilingMetadata] = []

    for filing_type in filing_types:
        if len(all_filings) >= max_results:
            break

        _throttle()
        params = {
            "q": '"earnings" OR "quarterly results" OR "financial results"',
            "dateRange": "custom",
            "startdt": start_date.isoformat(),
            "enddt": end_date.isoformat(),
            "forms": filing_type,
            "from": "0",
            "size": str(min(max_results - len(all_filings), 10)),
        }

        try:
            resp = httpx.get(
                f"https://efts.sec.gov/LATEST/search-index?q={params['q']}"
                f"&dateRange=custom&startdt={params['startdt']}&enddt={params['enddt']}"
                f"&forms={filing_type}",
                headers=_get_headers(),
                timeout=30.0,
            )
            resp.raise_for_status()
        except httpx.HTTPStatusError as e:
            console.log(f"[yellow]EFTS search failed for {filing_type}: {e}[/]")
            continue

        # Fallback: use the EDGAR full-text search API
        _throttle()
        try:
            search_url = "https://efts.sec.gov/LATEST/search-index"
            resp = httpx.get(
                search_url,
                params={
                    "q": f'"earnings" AND "{ticker}"',
                    "forms": filing_type,
                    "dateRange": "custom",
                    "startdt": start_date.isoformat(),
                    "enddt": end_date.isoformat(),
                },
                headers=_get_headers(),
                timeout=30.0,
            )
        except httpx.HTTPError:
            pass

    # If EFTS doesn't yield results, fall back to the submissions API
    if not all_filings:
        all_filings = _search_via_submissions(cik, ticker, start_date, end_date, max_results)

    console.log(f"  Found {len(all_filings)} earnings filings for {ticker.upper()}")
    return all_filings[:max_results]


def _search_via_submissions(
    cik: str,
    ticker: str,
    start_date: date,
    end_date: date,
    max_results: int,
) -> list[FilingMetadata]:
    """Fall back to the EDGAR submissions API to find filings by CIK."""
    _throttle()
    url = f"https://data.sec.gov/submissions/CIK{cik}.json"
    try:
        resp = httpx.get(url, headers=_get_headers(), timeout=30.0)
        resp.raise_for_status()
    except httpx.HTTPError as e:
        console.log(f"[red]Failed to fetch submissions for CIK {cik}: {e}[/]")
        return []

    data = resp.json()
    recent = data.get("filings", {}).get("recent", {})
    forms = recent.get("form", [])
    dates = recent.get("filingDate", [])
    accessions = recent.get("accessionNumber", [])
    primary_docs = recent.get("primaryDocument", [])
    company_name = data.get("name", ticker.upper())

    target_forms = {"8-K", "10-Q", "10-K"}
    filings: list[FilingMetadata] = []

    for i, form in enumerate(forms):
        if form not in target_forms:
            continue
        filed = date.fromisoformat(dates[i])
        if filed < start_date or filed > end_date:
            continue

        accession_clean = accessions[i].replace("-", "")
        filing_url = (
            f"https://www.sec.gov/Archives/edgar/data/{cik.lstrip('0')}"
            f"/{accession_clean}/{primary_docs[i]}"
        )

        filings.append(
            FilingMetadata(
                accession_number=accessions[i],
                filing_type=form,
                filed_date=filed,
                filing_url=filing_url,
                company_cik=cik,
                company_name=company_name,
            )
        )

        if len(filings) >= max_results:
            break

    return filings


# ---------------------------------------------------------------------------
# Filing Text Extraction
# ---------------------------------------------------------------------------

def fetch_filing_text(filing: FilingMetadata) -> str:
    """Download a filing and extract clean text content.

    Strips HTML tags, collapses whitespace, and truncates to 100k characters.
    Returns empty string on failure.
    """
    _throttle()
    try:
        resp = httpx.get(filing.filing_url, headers=_get_headers(), timeout=60.0)
        resp.raise_for_status()
    except httpx.HTTPError as e:
        console.log(f"[red]Failed to fetch {filing.filing_url}: {e}[/]")
        return ""

    raw = resp.text

    # Strip HTML tags
    text = re.sub(r"<[^>]+>", " ", raw)
    # Decode common HTML entities
    text = text.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    text = text.replace("&nbsp;", " ").replace("&#8217;", "'").replace("&#8220;", '"')
    text = text.replace("&#8221;", '"')
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    # Truncate
    if len(text) > _MAX_TEXT_LENGTH:
        text = text[:_MAX_TEXT_LENGTH]

    return text


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def _infer_fiscal_quarter(filing_date: date) -> str:
    """Infer fiscal quarter label from filing date.

    Earnings for Q1 are typically filed in Q2, so we look back one quarter.
    """
    month = filing_date.month
    year = filing_date.year
    if month <= 3:
        return f"Q4 {year - 1}"
    elif month <= 6:
        return f"Q1 {year}"
    elif month <= 9:
        return f"Q2 {year}"
    else:
        return f"Q3 {year}"


def _transcript_cache_path(ticker: str, fiscal_quarter: str) -> Path:
    """Return the cache file path for a transcript."""
    cfg = get_config()
    safe_name = f"{ticker.upper()}_{fiscal_quarter.replace(' ', '_')}.json"
    return cfg.data_dir / "transcripts" / safe_name


def build_transcripts(
    ticker: str,
    start_date: date,
    end_date: date,
    max_transcripts: int = 10,
) -> list[EarningsTranscript]:
    """Fetch earnings filings and build transcript objects.

    Caches each transcript as JSON in data/transcripts/ so repeat runs
    skip the download.
    """
    cfg = get_config()
    console.log(f"[bold green]Building transcripts for {ticker.upper()}…[/]")

    filings = search_earnings_filings(ticker, start_date, end_date, max_results=max_transcripts)
    transcripts: list[EarningsTranscript] = []

    for filing in filings:
        fiscal_q = _infer_fiscal_quarter(filing.filed_date)
        cache_path = _transcript_cache_path(ticker, fiscal_q)

        # Check cache first
        if cfg.cache_enabled and cache_path.exists():
            console.log(f"  [dim]Cache hit: {cache_path.name}[/]")
            cached = json.loads(cache_path.read_text())
            transcripts.append(EarningsTranscript.model_validate(cached))
            continue

        # Fetch and extract text
        console.log(f"  Fetching {filing.filing_type} ({filing.filed_date})…")
        text = fetch_filing_text(filing)
        if not text:
            console.log(f"  [yellow]Skipping empty filing {filing.accession_number}[/]")
            continue

        transcript = EarningsTranscript(
            ticker=ticker.upper(),
            company_name=filing.company_name,
            fiscal_quarter=fiscal_q,
            filing_date=filing.filed_date,
            raw_text=text,
            filing_metadata=filing,
        )

        # Cache to disk
        if cfg.cache_enabled:
            cache_path.write_text(transcript.model_dump_json(indent=2))
            console.log(f"  [dim]Cached → {cache_path.name}[/]")

        transcripts.append(transcript)

    console.log(f"[bold green]Built {len(transcripts)} transcripts for {ticker.upper()}[/]")
    return transcripts


# ---------------------------------------------------------------------------
# Local File Loader
# ---------------------------------------------------------------------------

def load_transcript_from_file(
    path: str | Path,
    ticker: str,
    company_name: str,
    fiscal_quarter: str,
    filing_date: date,
) -> EarningsTranscript:
    """Load a transcript from a local text file (e.g. Seeking Alpha export).

    Args:
        path: Path to a plain-text transcript file.
        ticker: Stock ticker symbol.
        company_name: Full company name.
        fiscal_quarter: Quarter label (e.g. "Q3 2024").
        filing_date: Date of the earnings call.
    """
    text = Path(path).read_text(encoding="utf-8")
    return EarningsTranscript(
        ticker=ticker.upper(),
        company_name=company_name,
        fiscal_quarter=fiscal_quarter,
        filing_date=filing_date,
        raw_text=text,
    )
