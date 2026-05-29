from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class FinnhubNewsItem(BaseModel):
    """Raw article object as returned by Finnhub `/news` and `/company-news`."""

    model_config = ConfigDict(extra="ignore")

    id: int
    datetime: int = Field(description="Unix timestamp in seconds")
    headline: str
    summary: str
    url: str
    source: str
    category: str = ""
    image: str | None = None
    related: str = ""

    def published_at_utc(self) -> datetime:
        return datetime.fromtimestamp(self.datetime, tz=timezone.utc)


class Article(BaseModel):
    """Normalized article row (filled in Phase 2 ingestion)."""

    model_config = ConfigDict(extra="ignore")

    external_id: int
    published_at: datetime
    title: str
    summary: str
    url: str
    source: str
    category: str | None = None
    related: str | None = None
    image: str | None = None
    ingestion_source: Literal["market_news", "company_news"] | None = None
    symbol_requested: str | None = None
