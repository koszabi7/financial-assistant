from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import httpx
import pandas as pd
import pytest

from market_digest.config import Settings
from market_digest.digest import (
    build_market_corpus_bullets,
    generate_weekly_market_digest,
)


def _row(i: int, title: str, summary: str) -> dict:
    return {
        "external_id": i,
        "published_at": datetime(2026, 5, 10, 12, 0, tzinfo=timezone.utc),
        "title": title,
        "summary": summary,
        "url": f"https://e/{i}",
        "source": "Yahoo",
        "importance_score": float(10 - i),
    }


def test_build_corpus_respects_max_articles() -> None:
    rows = [_row(i, f"T{i}", "s") for i in range(5)]
    df = pd.DataFrame(rows)
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True)
    pack = build_market_corpus_bullets(df, max_articles=2, max_chars=50_000)
    assert pack.articles_used == 2
    assert pack.articles_in_slice == 2
    assert pack.articles_total == 5


def test_build_corpus_respects_char_budget() -> None:
    long = "x" * 500
    rows = [_row(1, "A", long), _row(2, "B", long)]
    df = pd.DataFrame(rows)
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True)
    pack = build_market_corpus_bullets(df, max_articles=10, max_chars=100)
    assert pack.articles_in_slice == 2
    assert pack.articles_used < 2 or pack.truncated_by_chars


def test_generate_digest_empty_without_llm() -> None:
    s = Settings(finnhub_api_key="x")
    out = generate_weekly_market_digest(s, pd.DataFrame(), window_label="test")
    assert "No market articles" in out


def test_generate_digest_patches_chain() -> None:
    rows = [_row(1, "Hi", "body")]
    df = pd.DataFrame(rows)
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True)
    s = Settings(finnhub_api_key="x", digest_max_chars=20_000)
    fake = MagicMock()
    fake.invoke.return_value = "## Primary themes\n\n- ok\n"
    with patch("market_digest.digest._make_digest_chain", return_value=fake):
        out = generate_weekly_market_digest(s, df, window_label="2026-05-01 to 2026-05-07")
    assert "Primary themes" in out
    fake.invoke.assert_called_once()


def test_generate_digest_surfaces_ollama_connect_error() -> None:
    rows = [_row(1, "Hi", "body")]
    df = pd.DataFrame(rows)
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True)
    s = Settings(finnhub_api_key="x", digest_max_chars=20_000)
    fake = MagicMock()
    fake.invoke.side_effect = httpx.ConnectError("connection refused")
    with patch("market_digest.digest._make_digest_chain", return_value=fake):
        with pytest.raises(RuntimeError) as ei:
            generate_weekly_market_digest(s, df, window_label="w")
    assert "Ollama" in str(ei.value) or "connect" in str(ei.value).lower()
