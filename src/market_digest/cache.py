from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field


MARKET_NEWS_FILENAME = "market_news.parquet"
COMPANY_NEWS_FILENAME = "company_news.parquet"
MANIFEST_FILENAME = "manifest.json"


class IngestManifest(BaseModel):
    """Written next to Parquet files after each successful ingest."""

    fetched_at: datetime = Field(description="UTC time when Finnhub calls finished")
    window_start_date: str
    window_end_date: str
    market_categories: list[str]
    watchlist_symbols: list[str]
    market_row_count: int
    company_row_count: int
    preprocess: dict[str, Any] | None = Field(
        default=None,
        description="Preprocess stats (row drops, embedding model id, etc.)",
    )


@dataclass
class CacheBundle:
    manifest: IngestManifest
    market_news: pd.DataFrame
    company_news: pd.DataFrame


def cache_paths(cache_dir: Path) -> tuple[Path, Path, Path]:
    base = Path(cache_dir)
    return (
        base / MARKET_NEWS_FILENAME,
        base / COMPANY_NEWS_FILENAME,
        base / MANIFEST_FILENAME,
    )


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def write_cache(
    cache_dir: Path,
    *,
    market_df: pd.DataFrame,
    company_df: pd.DataFrame,
    manifest: IngestManifest,
) -> None:
    market_path, company_path, manifest_path = cache_paths(cache_dir)
    _atomic_write_parquet(market_df, market_path)
    _atomic_write_parquet(company_df, company_path)
    payload = manifest.model_dump(mode="json")
    _atomic_write_bytes(
        manifest_path,
        (json.dumps(payload, indent=2) + "\n").encode("utf-8"),
    )


def read_cache(cache_dir: Path) -> CacheBundle | None:
    _, _, manifest_path = cache_paths(cache_dir)
    if not manifest_path.is_file():
        return None
    raw: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest = IngestManifest.model_validate(raw)
    market_path, company_path, _ = cache_paths(cache_dir)
    market_df = pd.read_parquet(market_path) if market_path.is_file() else pd.DataFrame()
    company_df = (
        pd.read_parquet(company_path) if company_path.is_file() else pd.DataFrame()
    )
    if "published_at" in market_df.columns:
        market_df["published_at"] = pd.to_datetime(market_df["published_at"], utc=True)
    if "published_at" in company_df.columns:
        company_df["published_at"] = pd.to_datetime(company_df["published_at"], utc=True)
    return CacheBundle(manifest=manifest, market_news=market_df, company_news=company_df)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)
