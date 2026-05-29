from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field


def _strip_os(s: str | None) -> str | None:
    if s is None:
        return None
    t = s.strip()
    return t or None


class Settings(BaseModel):
    """Application settings loaded from the environment (see `.env.example`)."""

    finnhub_api_key: str | None = Field(default=None, description="Finnhub API token")
    finnhub_base_url: str = Field(
        default="https://finnhub.io/api/v1",
        description="Finnhub REST base URL",
    )
    ollama_base_url: str = Field(
        default="http://127.0.0.1:11434",
        description="Ollama HTTP API base",
    )
    ollama_model_digest: str = Field(default="llama3.2")
    ollama_model_classification: str = Field(default="llama3.2")
    hf_embedding_model: str | None = Field(
        default=None,
        description="Optional Hugging Face model id for embeddings",
    )
    cache_dir: Path = Field(
        default=Path("data/cache"),
        description="Directory for Parquet snapshots and manifest",
    )
    finnhub_request_delay_sec: float = Field(
        default=0.35,
        ge=0.0,
        description="Pause between Finnhub calls to reduce rate-limit risk",
    )
    finnhub_ca_bundle: Path | None = Field(
        default=None,
        description="Optional path to a PEM CA bundle for HTTPS (overrides certifi default)",
    )
    finnhub_insecure_tls: bool = Field(
        default=False,
        description="If True, disable TLS certificate verification (dev only; insecure)",
    )
    embedding_dedupe_enabled: bool = Field(
        default=True,
        description="When HF_EMBEDDING_MODEL is set, run embedding near-dedupe unless disabled",
    )
    embedding_dedupe_threshold: float = Field(
        default=0.88,
        ge=0.0,
        le=1.0,
        description="Cosine similarity at or above = near-duplicate (newer row kept)",
    )
    digest_max_articles: int = Field(
        default=80,
        ge=1,
        le=500,
        description="Max market articles sent to the digest model (bounded context)",
    )
    digest_max_chars: int = Field(
        default=24_000,
        ge=2000,
        le=200_000,
        description="Soft cap on corpus characters for the digest prompt",
    )
    ollama_digest_temperature: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        description="Sampling temperature for digest generation",
    )
    watchlist_path: Path = Field(
        default=Path("data/watchlist.json"),
        description="JSON file with saved tickers (Phase 6)",
    )
    ollama_sentiment_temperature: float = Field(
        default=0.15,
        ge=0.0,
        le=1.0,
        description="Temperature for watchlist sentiment classification (Phase 7)",
    )
    ollama_card_summary_temperature: float = Field(
        default=0.2,
        ge=0.0,
        le=1.0,
        description="Temperature for feed card short/long summaries (Ollama)",
    )
    ollama_card_summary_structured_method: Literal["json_schema", "function_calling", "json_mode"] = Field(
        default="function_calling",
        description="LangChain structured-output mode for card summaries (Ollama compatibility)",
    )
    full_article_max_chars: int = Field(
        default=12_000,
        ge=500,
        le=100_000,
        description="Max characters of extracted article body sent to the card-summary model",
    )
    selenium_page_load_timeout_sec: float = Field(
        default=25.0,
        ge=5.0,
        le=120.0,
        description="Selenium page load timeout (seconds) when fetching full articles",
    )
    selenium_headless: bool = Field(
        default=True,
        description="Run Chrome headless for full-article fetch",
    )

    def finnhub_base_url_normalized(self) -> str:
        return self.finnhub_base_url.rstrip("/")


@lru_cache
def load_settings() -> Settings:
    """Load `.env` from the current working directory, then read settings."""
    load_dotenv()
    cache_raw = _strip_os(os.getenv("MARKET_DIGEST_CACHE_DIR"))
    delay_raw = _strip_os(os.getenv("FINNHUB_REQUEST_DELAY_SEC"))
    finnhub_delay = float(delay_raw) if delay_raw is not None else 0.35
    insecure_raw = (_strip_os(os.getenv("FINNHUB_INSECURE_TLS")) or "").lower()
    finnhub_insecure = insecure_raw in ("1", "true", "yes")
    ca_bundle_raw = _strip_os(os.getenv("FINNHUB_CA_BUNDLE"))
    emb_en_raw = _strip_os(os.getenv("EMBEDDING_DEDUPE_ENABLED"))
    if emb_en_raw is None:
        embedding_dedupe_enabled = True
    else:
        embedding_dedupe_enabled = emb_en_raw.lower() in ("1", "true", "yes")
    emb_th_raw = _strip_os(os.getenv("EMBEDDING_DEDUPE_THRESHOLD"))
    emb_threshold = float(emb_th_raw) if emb_th_raw is not None else 0.88
    max_art_raw = _strip_os(os.getenv("OLLAMA_DIGEST_MAX_ARTICLES"))
    max_chars_raw = _strip_os(os.getenv("OLLAMA_DIGEST_MAX_CHARS"))
    digest_max_articles = int(max_art_raw) if max_art_raw is not None else 80
    digest_max_chars = int(max_chars_raw) if max_chars_raw is not None else 24_000
    temp_raw = _strip_os(os.getenv("OLLAMA_DIGEST_TEMPERATURE"))
    digest_temp = float(temp_raw) if temp_raw is not None else 0.25
    wl_raw = _strip_os(os.getenv("MARKET_DIGEST_WATCHLIST_PATH"))
    sent_temp_raw = _strip_os(os.getenv("OLLAMA_SENTIMENT_TEMPERATURE"))
    sentiment_temp = float(sent_temp_raw) if sent_temp_raw is not None else 0.15
    card_sum_temp_raw = _strip_os(os.getenv("OLLAMA_CARD_SUMMARY_TEMPERATURE"))
    card_summary_temp = float(card_sum_temp_raw) if card_sum_temp_raw is not None else 0.2
    card_struct_raw = (_strip_os(os.getenv("OLLAMA_CARD_SUMMARY_STRUCTURED_METHOD")) or "").lower()
    if card_struct_raw == "json_schema":
        card_struct_method: Literal["json_schema", "function_calling", "json_mode"] = "json_schema"
    elif card_struct_raw == "json_mode":
        card_struct_method = "json_mode"
    else:
        card_struct_method = "function_calling"
    fa_max_raw = _strip_os(os.getenv("FULL_ARTICLE_MAX_CHARS"))
    full_article_max_chars = int(fa_max_raw) if fa_max_raw is not None else 12_000
    sel_to_raw = _strip_os(os.getenv("SELENIUM_PAGE_LOAD_TIMEOUT_SEC"))
    selenium_page_load_timeout_sec = float(sel_to_raw) if sel_to_raw is not None else 25.0
    sel_head_raw = (_strip_os(os.getenv("SELENIUM_HEADLESS")) or "").lower()
    selenium_headless = sel_head_raw not in ("0", "false", "no")
    return Settings(
        finnhub_api_key=_strip_os(os.getenv("FINNHUB_API_KEY")),
        finnhub_base_url=_strip_os(os.getenv("FINNHUB_BASE_URL"))
        or "https://finnhub.io/api/v1",
        ollama_base_url=_strip_os(os.getenv("OLLAMA_BASE_URL"))
        or "http://127.0.0.1:11434",
        ollama_model_digest=_strip_os(os.getenv("OLLAMA_MODEL_DIGEST")) or "llama3.2",
        ollama_model_classification=_strip_os(os.getenv("OLLAMA_MODEL_CLASSIFICATION"))
        or "llama3.2",
        hf_embedding_model=_strip_os(os.getenv("HF_EMBEDDING_MODEL")),
        cache_dir=Path(cache_raw) if cache_raw else Path("data/cache"),
        finnhub_request_delay_sec=finnhub_delay,
        finnhub_ca_bundle=Path(ca_bundle_raw) if ca_bundle_raw else None,
        finnhub_insecure_tls=finnhub_insecure,
        embedding_dedupe_enabled=embedding_dedupe_enabled,
        embedding_dedupe_threshold=emb_threshold,
        digest_max_articles=digest_max_articles,
        digest_max_chars=digest_max_chars,
        ollama_digest_temperature=digest_temp,
        watchlist_path=Path(wl_raw) if wl_raw else Path("data/watchlist.json"),
        ollama_sentiment_temperature=sentiment_temp,
        ollama_card_summary_temperature=card_summary_temp,
        ollama_card_summary_structured_method=card_struct_method,
        full_article_max_chars=full_article_max_chars,
        selenium_page_load_timeout_sec=selenium_page_load_timeout_sec,
        selenium_headless=selenium_headless,
    )
