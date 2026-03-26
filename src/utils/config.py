"""Application configuration loaded from environment variables."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

import os

load_dotenv()

_config: Config | None = None


@dataclass(frozen=True)
class Config:
    """Immutable application configuration."""

    anthropic_api_key: str = ""
    claude_model: str = "claude-sonnet-4-20250514"
    max_concurrent_analyses: int = 5
    sec_user_agent: str = ""
    data_dir: Path = Path("./data")
    cache_enabled: bool = True

    def __post_init__(self) -> None:
        for subdir in ("transcripts", "analyses", "cache"):
            (self.data_dir / subdir).mkdir(parents=True, exist_ok=True)

    def validate(self) -> list[str]:
        """Return a list of configuration errors. Empty list means valid."""
        errors: list[str] = []
        if not self.anthropic_api_key:
            errors.append("ANTHROPIC_API_KEY is not set")
        if not self.sec_user_agent or "your" in self.sec_user_agent.lower():
            errors.append(
                "SEC_EDGAR_USER_AGENT must be set to your real name and email "
                "(not the placeholder)"
            )
        return errors


def get_config() -> Config:
    """Return the singleton Config instance, creating it on first call."""
    global _config
    if _config is None:
        _config = Config(
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY", ""),
            claude_model=os.getenv("CLAUDE_MODEL", "claude-sonnet-4-20250514"),
            max_concurrent_analyses=int(os.getenv("MAX_CONCURRENT_ANALYSES", "5")),
            sec_user_agent=os.getenv("SEC_EDGAR_USER_AGENT", ""),
            data_dir=Path(os.getenv("DATA_DIR", "./data")),
            cache_enabled=os.getenv("CACHE_ENABLED", "true").lower() == "true",
        )
    return _config
