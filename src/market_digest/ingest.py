from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

import pandas as pd

from market_digest.cache import IngestManifest, utcnow, write_cache
from market_digest.config import Settings
from market_digest.finnhub import FinnhubClient, MarketNewsCategory
from market_digest.models import Article
from market_digest.normalize import articles_to_dataframe, raw_finnhub_to_article
from market_digest.preprocess import preprocess_both_tables
from market_digest.time_window import WeekWindow

_LOGGER = logging.getLogger(__name__)


@dataclass
class IngestResult:
    window: WeekWindow
    manifest: IngestManifest
    market_news: pd.DataFrame
    company_news: pd.DataFrame


def _sleep(settings: Settings) -> None:
    d = settings.finnhub_request_delay_sec
    if d > 0:
        time.sleep(d)


def fetch_market_news_dataframe(
    client: FinnhubClient,
    window: WeekWindow,
    *,
    categories: Sequence[MarketNewsCategory] = ("general",),
    settings_for_delay: Settings | None = None,
) -> pd.DataFrame:
    """GET ``/news`` per category, keep rows whose UNIX time lies in ``window``, dedupe by ``id``."""
    articles: list[Article] = []
    seen: set[int] = set()
    settings = settings_for_delay
    for i, cat in enumerate(categories):
        if i and settings is not None:
            _sleep(settings)
        raw_rows = client.market_news(cat)
        for row in raw_rows:
            ts = int(row.get("datetime", 0))
            if not window.contains_unix_ts(ts):
                continue
            rid = int(row.get("id", 0))
            if rid in seen:
                continue
            seen.add(rid)
            articles.append(
                raw_finnhub_to_article(row, ingestion_source="market_news"),
            )
    return articles_to_dataframe(articles)


def fetch_company_news_dataframe(
    client: FinnhubClient,
    window: WeekWindow,
    symbols: Sequence[str],
    *,
    settings: Settings,
) -> pd.DataFrame:
    """GET ``/company-news`` per symbol (date range from ``window``), dedupe by (id, symbol)."""
    normalized = [s.strip().upper() for s in symbols if s.strip()]
    if not normalized:
        return articles_to_dataframe([])
    frames: list[pd.DataFrame] = []
    for i, sym in enumerate(normalized):
        if i:
            _sleep(settings)
        raw_rows = client.company_news(
            sym,
            date_from=window.from_date_str,
            date_to=window.to_date_str,
        )
        arts = [
            raw_finnhub_to_article(
                row,
                ingestion_source="company_news",
                symbol_requested=sym,
            )
            for row in raw_rows
        ]
        frames.append(articles_to_dataframe(arts))
    if not frames:
        return articles_to_dataframe([])
    out = pd.concat(frames, ignore_index=True)
    if out.empty:
        return out
    return out.drop_duplicates(subset=["external_id", "symbol_requested"], keep="first")


def ingest_and_cache(
    settings: Settings,
    *,
    watchlist_symbols: Sequence[str] = (),
    categories: Sequence[MarketNewsCategory] = ("general",),
    ref: datetime | None = None,
) -> IngestResult:
    """Fetch Finnhub market + company news for the last 7 UTC calendar days and write Parquet cache."""
    window = WeekWindow.last_n_calendar_days(7, ref=ref)
    cats = tuple(dict.fromkeys(categories))
    wl = [s.strip().upper() for s in watchlist_symbols if s.strip()]

    _LOGGER.info(
        "Ingest start: window %s → %s, categories=%s, watchlist=%s",
        window.from_date_str,
        window.to_date_str,
        list(cats),
        wl,
    )

    with FinnhubClient(settings) as client:
        market_df = fetch_market_news_dataframe(
            client,
            window,
            categories=cats,
            settings_for_delay=settings,
        )
        if wl:
            _sleep(settings)
        company_df = fetch_company_news_dataframe(
            client,
            window,
            wl,
            settings=settings,
        )

    market_raw_n = int(len(market_df))
    company_raw_n = int(len(company_df))
    market_df, company_df, prep = preprocess_both_tables(market_df, company_df, settings)
    prep["market_rows_raw"] = market_raw_n
    prep["company_rows_raw"] = company_raw_n

    manifest = IngestManifest(
        fetched_at=utcnow(),
        window_start_date=window.from_date_str,
        window_end_date=window.to_date_str,
        market_categories=list(cats),
        watchlist_symbols=wl,
        market_row_count=int(len(market_df)),
        company_row_count=int(len(company_df)),
        preprocess=prep,
    )
    write_cache(
        settings.cache_dir,
        market_df=market_df,
        company_df=company_df,
        manifest=manifest,
    )
    _LOGGER.info(
        "Ingest done: market_rows=%s company_rows=%s fetched_at=%s",
        manifest.market_row_count,
        manifest.company_row_count,
        manifest.fetched_at.isoformat(),
    )
    return IngestResult(
        window=window,
        manifest=manifest,
        market_news=market_df,
        company_news=company_df,
    )
