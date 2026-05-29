from __future__ import annotations

from datetime import date, datetime, timezone

import httpx

from market_digest.cache import IngestManifest, read_cache, utcnow, write_cache
from market_digest.config import Settings
from market_digest.finnhub import FinnhubClient
from market_digest.ingest import fetch_company_news_dataframe, fetch_market_news_dataframe
from market_digest.time_window import WeekWindow


def _article(
    aid: int,
    ts: int,
    headline: str = "H",
    related: str = "",
) -> dict:
    return {
        "category": "technology",
        "datetime": ts,
        "headline": headline,
        "id": aid,
        "image": None,
        "related": related,
        "source": "Yahoo",
        "summary": "S",
        "url": f"https://example.com/{aid}",
    }


def test_fetch_market_news_filters_by_window_and_dedupes_ids() -> None:
    w = WeekWindow(start_date=date(2026, 5, 8), end_date=date(2026, 5, 14))
    inside = w.start_ts_inclusive + 3600
    outside = w.start_ts_inclusive - 10
    dup_id = 99
    payload = [
        _article(1, inside),
        _article(2, outside),
        _article(dup_id, inside, headline="A"),
        _article(dup_id, inside + 1, headline="B"),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        assert "/news" in str(request.url)
        return httpx.Response(200, json=payload)

    transport = httpx.MockTransport(handler)
    settings = Settings(finnhub_api_key="k", finnhub_request_delay_sec=0.0)

    with httpx.Client(transport=transport) as http:
        client = FinnhubClient(settings, client=http, client_owned=False)
        df = fetch_market_news_dataframe(
            client,
            w,
            categories=("general",),
            settings_for_delay=settings,
        )
    assert len(df) == 2
    assert set(df["external_id"].tolist()) == {1, dup_id}


def test_write_and_read_cache_roundtrip(tmp_path) -> None:
    w = WeekWindow(start_date=date(2026, 5, 8), end_date=date(2026, 5, 14))
    inside = w.start_ts_inclusive + 60

    def handler(request: httpx.Request) -> httpx.Response:
        u = str(request.url)
        if "/news" in u:
            return httpx.Response(200, json=[_article(1, inside)])
        if "/company-news" in u:
            return httpx.Response(200, json=[_article(2, inside, headline="Co")])
        return httpx.Response(404, json={"error": "not found"})

    transport = httpx.MockTransport(handler)
    settings = Settings(
        finnhub_api_key="k",
        cache_dir=tmp_path,
        finnhub_request_delay_sec=0.0,
    )

    with httpx.Client(transport=transport) as http:
        client = FinnhubClient(settings, client=http, client_owned=False)
        market_df = fetch_market_news_dataframe(
            client, w, categories=("general",), settings_for_delay=settings
        )
        company_df = fetch_company_news_dataframe(
            client, w, ["AAPL"], settings=settings
        )
        manifest = IngestManifest(
            fetched_at=utcnow(),
            window_start_date=w.from_date_str,
            window_end_date=w.to_date_str,
            market_categories=["general"],
            watchlist_symbols=["AAPL"],
            market_row_count=len(market_df),
            company_row_count=len(company_df),
        )
        write_cache(tmp_path, market_df=market_df, company_df=company_df, manifest=manifest)

    bundle = read_cache(tmp_path)
    assert bundle is not None
    assert len(bundle.market_news) == 1
    assert len(bundle.company_news) == 1
    assert bundle.company_news.iloc[0]["symbol_requested"] == "AAPL"
