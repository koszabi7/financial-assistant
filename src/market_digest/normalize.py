from __future__ import annotations

from typing import Any, Literal

import pandas as pd

from market_digest.models import Article, FinnhubNewsItem


def raw_finnhub_to_article(
    row: dict[str, Any],
    *,
    ingestion_source: Literal["market_news", "company_news"],
    symbol_requested: str | None = None,
) -> Article:
    item = FinnhubNewsItem.model_validate(row)
    cat = item.category.strip() or None
    rel = item.related.strip() or None
    return Article(
        external_id=item.id,
        published_at=item.published_at_utc(),
        title=item.headline,
        summary=item.summary,
        url=item.url,
        source=item.source,
        category=cat,
        related=rel,
        image=item.image,
        ingestion_source=ingestion_source,
        symbol_requested=symbol_requested,
    )


def articles_to_dataframe(articles: list[Article]) -> pd.DataFrame:
    if not articles:
        return empty_articles_dataframe()
    rows = [a.model_dump(mode="python") for a in articles]
    df = pd.DataFrame(rows)
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True)
    return df


def empty_articles_dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "external_id": pd.Series(dtype="Int64"),
            "published_at": pd.Series(dtype="datetime64[ns, UTC]"),
            "title": pd.Series(dtype=object),
            "summary": pd.Series(dtype=object),
            "url": pd.Series(dtype=object),
            "source": pd.Series(dtype=object),
            "category": pd.Series(dtype=object),
            "related": pd.Series(dtype=object),
            "image": pd.Series(dtype=object),
            "ingestion_source": pd.Series(dtype=object),
            "symbol_requested": pd.Series(dtype=object),
        }
    )
