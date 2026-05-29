from __future__ import annotations

from unittest.mock import MagicMock

import pandas as pd

from market_digest.config import Settings
from market_digest.sentiment import (
    SENTIMENT_PROMPT_VERSION,
    SentimentResult,
    enrich_watchlist_dataframe_with_sentiment,
    get_cached_sentiment,
    put_cached_sentiment,
    sentiment_cache_stats,
    sentiment_db_path,
)


def _settings(cache_dir) -> Settings:
    return Settings(finnhub_api_key="x", cache_dir=cache_dir)


def test_sentiment_cache_roundtrip(tmp_path) -> None:
    s = _settings(tmp_path)
    db = sentiment_db_path(s)
    assert not db.is_file()
    assert get_cached_sentiment(
        db,
        article_id=42,
        ticker="aapl",
        model="m1",
        prompt_version="1",
    ) is None

    put_cached_sentiment(
        db,
        article_id=42,
        ticker="aapl",
        model="m1",
        prompt_version="1",
        result=SentimentResult(label="positive", confidence=0.8, rationale="upbeat tone"),
    )
    got = get_cached_sentiment(
        db,
        article_id=42,
        ticker="AAPL",
        model="m1",
        prompt_version="1",
    )
    assert got is not None
    assert got.label == "positive"
    assert got.confidence == 0.8
    assert got.rationale == "upbeat tone"
    assert sentiment_cache_stats(db)["rows"] == 1


def test_put_cached_sentiment_upserts(tmp_path) -> None:
    s = _settings(tmp_path)
    db = sentiment_db_path(s)
    put_cached_sentiment(
        db,
        article_id=1,
        ticker="MSFT",
        model="m",
        prompt_version=SENTIMENT_PROMPT_VERSION,
        result=SentimentResult(label="neutral", rationale="first"),
    )
    put_cached_sentiment(
        db,
        article_id=1,
        ticker="msft",
        model="m",
        prompt_version=SENTIMENT_PROMPT_VERSION,
        result=SentimentResult(label="negative", rationale="revised"),
    )
    got = get_cached_sentiment(
        db,
        article_id=1,
        ticker="MSFT",
        model="m",
        prompt_version=SENTIMENT_PROMPT_VERSION,
    )
    assert got is not None
    assert got.label == "negative"
    assert got.rationale == "revised"
    assert sentiment_cache_stats(db)["rows"] == 1


def test_enrich_empty_dataframe(tmp_path) -> None:
    s = _settings(tmp_path)
    out = enrich_watchlist_dataframe_with_sentiment(pd.DataFrame(), s)
    assert out.empty


def test_enrich_calls_llm_once_then_cache(tmp_path) -> None:
    s = _settings(tmp_path)
    s = s.model_copy(update={"ollama_model_classification": "test-model"})
    df = pd.DataFrame(
        [
            {
                "external_id": 100,
                "symbol_requested": "NVDA",
                "title": "Chip firm outlook",
                "summary": "Analysts discuss demand.",
            },
        ]
    )
    fake = MagicMock()
    fake.invoke.return_value = SentimentResult(
        label="neutral",
        confidence=0.4,
        rationale="Mostly factual.",
    )

    out1 = enrich_watchlist_dataframe_with_sentiment(df, s, chain=fake)
    assert fake.invoke.call_count == 1
    assert out1["sentiment_label"].iloc[0] == "neutral"
    assert out1["sentiment_confidence"].iloc[0] == 0.4

    fake.reset_mock()
    out2 = enrich_watchlist_dataframe_with_sentiment(df, s, chain=fake)
    assert fake.invoke.call_count == 0
    assert out2["sentiment_label"].iloc[0] == "neutral"


def test_enrich_skips_row_without_id_or_symbol(tmp_path) -> None:
    s = _settings(tmp_path)
    df = pd.DataFrame(
        [
            {"external_id": 0, "symbol_requested": "AAPL", "title": "a", "summary": "b"},
            {"external_id": 1, "symbol_requested": "", "title": "a", "summary": "b"},
        ]
    )
    fake = MagicMock()
    out = enrich_watchlist_dataframe_with_sentiment(df, s, chain=fake)
    assert fake.invoke.call_count == 0
    assert out["sentiment_label"].isna().all()
