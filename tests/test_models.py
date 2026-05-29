from __future__ import annotations

from datetime import datetime, timezone

from market_digest.models import FinnhubNewsItem


def test_finnhub_news_item_published_at_utc() -> None:
    item = FinnhubNewsItem(
        id=1,
        datetime=1596589501,
        headline="H",
        summary="S",
        url="https://example.com",
        source="Yahoo",
    )
    assert item.published_at_utc() == datetime.fromtimestamp(
        1596589501, tz=timezone.utc
    )
