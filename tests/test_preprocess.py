from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import patch

import numpy as np
import pandas as pd

from market_digest.config import Settings
from market_digest.normalize import empty_articles_dataframe
from market_digest.preprocess import (
    add_importance_score,
    canonical_url,
    normalize_cell,
    normalize_title_for_dedupe,
    preprocess_article_table,
    preprocess_both_tables,
)


def test_canonical_url_strips_utm() -> None:
    u = "https://Example.COM/path/?utm_source=x&foo=1#frag"
    assert "utm_source" not in canonical_url(u)
    assert "foo=1" in canonical_url(u) or "foo%3D1" in canonical_url(u)


def test_normalize_cell_strips_tags() -> None:
    assert normalize_cell("<p>Hello</p>  world") == "Hello world"


def test_normalize_title_for_dedupe() -> None:
    assert normalize_title_for_dedupe("Apple: Big News!!") == "apple big news"


def test_rule_dedupe_drops_same_canonical_url() -> None:
    ts = datetime(2026, 5, 10, 12, 0, tzinfo=timezone.utc)
    df = pd.DataFrame(
        [
            {
                "external_id": 1,
                "published_at": ts,
                "title": "A",
                "summary": "s",
                "url": "https://x.com/a?utm_source=1",
                "source": "Yahoo",
                "category": None,
                "related": None,
                "image": None,
                "ingestion_source": "market_news",
                "symbol_requested": None,
            },
            {
                "external_id": 2,
                "published_at": ts,
                "title": "B",
                "summary": "t",
                "url": "https://x.com/a?utm_source=2",
                "source": "Yahoo",
                "category": None,
                "related": None,
                "image": None,
                "ingestion_source": "market_news",
                "symbol_requested": None,
            },
        ]
    )
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True)
    settings = Settings(finnhub_api_key="x")
    out, stats = preprocess_article_table(df, settings, apply_embedding_dedupe=False)
    assert len(out) == 1
    assert stats.dropped_duplicate_url == 1
    assert "importance_score" in out.columns


def test_title_day_dedupe_keeps_distinct_days() -> None:
    df = pd.DataFrame(
        [
            {
                "external_id": i,
                "published_at": datetime(2026, 5, d, 12, 0, tzinfo=timezone.utc),
                "title": "Same headline",
                "summary": "x",
                "url": f"https://e.com/{i}",
                "source": "Yahoo",
                "category": None,
                "related": None,
                "image": None,
                "ingestion_source": "market_news",
                "symbol_requested": None,
            }
            for i, d in enumerate([10, 11], start=1)
        ]
    )
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True)
    settings = Settings(finnhub_api_key="x")
    out, stats = preprocess_article_table(df, settings, apply_embedding_dedupe=False)
    assert len(out) == 2
    assert stats.dropped_duplicate_title_day == 0


def test_embedding_dedupe_mocked() -> None:
    df = pd.DataFrame(
        [
            {
                "external_id": 1,
                "published_at": datetime(2026, 5, 14, 12, 0, tzinfo=timezone.utc),
                "title": "Old",
                "summary": "a",
                "url": "https://e.com/1",
                "source": "Yahoo",
                "category": None,
                "related": None,
                "image": None,
                "ingestion_source": "market_news",
                "symbol_requested": None,
            },
            {
                "external_id": 2,
                "published_at": datetime(2026, 5, 14, 13, 0, tzinfo=timezone.utc),
                "title": "New",
                "summary": "a",
                "url": "https://e.com/2",
                "source": "Yahoo",
                "category": None,
                "related": None,
                "image": None,
                "ingestion_source": "market_news",
                "symbol_requested": None,
            },
        ]
    )
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True)
    settings = Settings(
        finnhub_api_key="x",
        hf_embedding_model="dummy-model",
        embedding_dedupe_threshold=0.99,
    )
    emb = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    with patch("market_digest.preprocess._embedding_encode", return_value=emb):
        out, stats = preprocess_article_table(df, settings, apply_embedding_dedupe=True)
    assert len(out) == 1
    assert out.iloc[0]["external_id"] == 2
    assert stats.dropped_near_duplicate_embedding == 1


def test_add_importance_score_monotonic_in_recency() -> None:
    ref = pd.Timestamp("2026-05-14T12:00:00Z")
    df = pd.DataFrame(
        {
            "published_at": pd.to_datetime(
                ["2026-05-14T11:00:00Z", "2026-05-10T12:00:00Z"],
                utc=True,
            ),
            "source": ["Yahoo", "Yahoo"],
        }
    )
    out = add_importance_score(df, ref=ref)
    assert out.loc[0, "importance_score"] > out.loc[1, "importance_score"]


def test_preprocess_both_tables_respects_embedding_flag() -> None:
    empty_m = empty_articles_dataframe()
    settings = Settings(finnhub_api_key="x", hf_embedding_model=None)
    m, c, st = preprocess_both_tables(empty_m, empty_m.copy(), settings)
    assert st["embedding_model"] is None
    assert m.empty and c.empty
