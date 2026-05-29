"""Persisted user watchlist (Phase 6) — JSON file with tickers and optional display names."""

from __future__ import annotations

import json
from collections.abc import Collection
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, Field, field_validator


class WatchlistEntry(BaseModel):
    """One row in the saved watchlist."""

    ticker: str = Field(min_length=1, max_length=32)
    company_name: str | None = Field(default=None, max_length=200)

    @field_validator("ticker", mode="before")
    @classmethod
    def _norm_ticker(cls, v: object) -> str:
        if v is None:
            raise ValueError("ticker is required")
        s = str(v).strip().upper()
        if not s or s.lower() == "nan":
            raise ValueError("ticker must be non-empty")
        return s

    @field_validator("company_name", mode="before")
    @classmethod
    def _blank_name(cls, v: object) -> str | None:
        if v is None:
            return None
        s = str(v).strip()
        return s or None


class WatchlistFile(BaseModel):
    entries: list[WatchlistEntry] = Field(default_factory=list)


def load_watchlist(path: Path) -> list[WatchlistEntry]:
    """Load watchlist from JSON; return empty list if file is missing."""
    path = Path(path)
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Watchlist file is not valid JSON ({path}): {exc.msg} at line {exc.lineno}"
        ) from exc
    if isinstance(raw, list):
        entries: list[WatchlistEntry] = []
        for x in raw:
            if isinstance(x, str):
                entries.append(WatchlistEntry(ticker=x))
            else:
                entries.append(WatchlistEntry.model_validate(x))
        return entries
    if isinstance(raw, dict):
        return WatchlistFile.model_validate(raw).entries
    raise ValueError("Watchlist JSON must be a list or {\"entries\": [...]}")


def save_watchlist(path: Path, entries: list[WatchlistEntry]) -> None:
    """Atomically write ``{"entries": [...]}``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    deduped: list[WatchlistEntry] = []
    for e in entries:
        if e.ticker in seen:
            continue
        seen.add(e.ticker)
        deduped.append(e)
    payload = WatchlistFile(entries=deduped).model_dump(mode="json")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def symbols_for_ingest(entries: list[WatchlistEntry]) -> list[str]:
    """Ordered unique tickers for Finnhub ``/company-news``."""
    return list(dict.fromkeys(e.ticker for e in entries))


def merge_symbol_lists(*lists: list[str]) -> list[str]:
    """Merge multiple ticker lists preserving order, uppercasing, skipping empties."""
    out: list[str] = []
    seen: set[str] = set()
    for lst in lists:
        for s in lst:
            t = s.strip().upper()
            if not t or t in seen:
                continue
            seen.add(t)
            out.append(t)
    return out


def filter_company_news_for_watchlist(
    company_df: pd.DataFrame,
    tickers: list[str],
) -> pd.DataFrame:
    """Return rows whose ``symbol_requested`` is in ``tickers`` (case-insensitive)."""
    if company_df.empty or not tickers:
        return company_df
    if "symbol_requested" not in company_df.columns:
        return company_df
    want = {t.strip().upper() for t in tickers if str(t).strip()}
    if not want:
        return company_df
    sym = company_df["symbol_requested"].astype(str).str.upper()
    return company_df.loc[sym.isin(want)].reset_index(drop=True)


_SENTIMENT_TRIPLES = frozenset({"positive", "negative", "neutral"})


def filter_dataframe_by_sentiment_labels(
    df: pd.DataFrame,
    labels: Collection[str],
) -> pd.DataFrame:
    """Keep rows whose ``sentiment_label`` is one of ``labels`` (case-insensitive).

    If **all three** standard labels are selected, **unlabeled** rows (null/blank label) are kept too.
    If only a subset is selected, only rows with a matching non-null label are kept.

    When ``sentiment_label`` is missing from ``df``, returns a copy of ``df`` only if **all three**
    standard labels are selected; otherwise returns zero rows (labels are not available yet).

    When ``labels`` is empty, returns a zero-row frame with the same columns as ``df``.
    """
    if df.empty:
        return df.copy()
    want = frozenset(str(x).strip().lower() for x in labels if str(x).strip())
    if not want:
        return df.iloc[0:0].copy()
    if "sentiment_label" not in df.columns:
        if want == _SENTIMENT_TRIPLES:
            return df.copy()
        return df.iloc[0:0].copy()
    if want == _SENTIMENT_TRIPLES:
        return df.copy()

    lab = df["sentiment_label"]

    def _norm(v: object) -> str | None:
        if v is None:
            return None
        try:
            if pd.isna(v):
                return None
        except TypeError:
            return None
        s = str(v).strip().lower()
        return s if s in _SENTIMENT_TRIPLES else None

    nn = lab.map(_norm)
    mask = nn.isin(set(want))
    return df.loc[mask].copy()
