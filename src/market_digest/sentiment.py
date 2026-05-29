"""Phase 7: watchlist article sentiment via Ollama + LangChain, with SQLite cache."""

from __future__ import annotations

import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import pandas as pd
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

from market_digest.config import Settings

_LOGGER = logging.getLogger(__name__)

SENTIMENT_PROMPT_VERSION = "1"

SENTIMENT_SYSTEM = """You classify how a **news article's tone** relates to **one company** identified by its stock ticker.

You describe the **slant of the coverage toward that company** (supportive, critical, or balanced), based only on the headline and snippet provided.

Rules:
- Output must match the requested structured schema (no extra prose).
- Choose **neutral** when the article is factual/balanced or the company is only mentioned in passing.
- **Do not** predict stock prices or returns. **Do not** recommend buying or selling.
- **Do not** give investment advice. If the text is insufficient, choose **neutral** and say so briefly in rationale."""

SENTIMENT_HUMAN = """Company ticker: **{ticker}**

Headline: {title}

Snippet: {summary}

Return the structured sentiment assessment."""

UI_SENTIMENT_DISCLAIMER = (
    "**Disclaimer:** Labels reflect **automated tone-of-coverage guesses** from a local model. "
    "They are **not** trading signals, price forecasts, or professional advice."
)


class SentimentResult(BaseModel):
    """Structured LLM output for one article + ticker."""

    label: Literal["positive", "negative", "neutral"]
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    rationale: str = Field(max_length=600)


def sentiment_db_path(settings: Settings) -> Path:
    return Path(settings.cache_dir) / "sentiment.sqlite"


def _init_db(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS article_sentiment (
            article_id INTEGER NOT NULL,
            ticker TEXT NOT NULL,
            model TEXT NOT NULL,
            prompt_version TEXT NOT NULL,
            label TEXT NOT NULL,
            confidence REAL,
            rationale TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (article_id, ticker, model, prompt_version)
        )
        """
    )
    conn.commit()


def get_cached_sentiment(
    path: Path,
    *,
    article_id: int,
    ticker: str,
    model: str,
    prompt_version: str,
) -> SentimentResult | None:
    if not path.is_file():
        return None
    conn = sqlite3.connect(path)
    try:
        _init_db(conn)
        cur = conn.execute(
            """
            SELECT label, confidence, rationale FROM article_sentiment
            WHERE article_id = ? AND ticker = ? AND model = ? AND prompt_version = ?
            """,
            (article_id, ticker.upper(), model, prompt_version),
        )
        row = cur.fetchone()
        if row is None:
            return None
        lab, conf, rat = row
        return SentimentResult(
            label=lab,  # type: ignore[arg-type]
            confidence=conf,
            rationale=rat,
        )
    finally:
        conn.close()


def put_cached_sentiment(
    path: Path,
    *,
    article_id: int,
    ticker: str,
    model: str,
    prompt_version: str,
    result: SentimentResult,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    try:
        _init_db(conn)
        ts = datetime.now(timezone.utc).isoformat()
        conn.execute(
            """
            INSERT INTO article_sentiment
            (article_id, ticker, model, prompt_version, label, confidence, rationale, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(article_id, ticker, model, prompt_version) DO UPDATE SET
                label = excluded.label,
                confidence = excluded.confidence,
                rationale = excluded.rationale,
                updated_at = excluded.updated_at
            """,
            (
                article_id,
                ticker.upper(),
                model,
                prompt_version,
                result.label,
                result.confidence,
                result.rationale,
                ts,
            ),
        )
        conn.commit()
    finally:
        conn.close()


def _make_sentiment_chain(settings: Settings):
    llm = ChatOllama(
        model=settings.ollama_model_classification,
        base_url=settings.ollama_base_url.rstrip("/"),
        temperature=float(settings.ollama_sentiment_temperature),
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SENTIMENT_SYSTEM),
            ("human", SENTIMENT_HUMAN),
        ]
    )
    structured = llm.with_structured_output(SentimentResult)
    return prompt | structured


def classify_article_sentiment(
    *,
    title: str,
    summary: str,
    ticker: str,
    settings: Settings,
    chain=None,
) -> SentimentResult:
    """One Ollama call for a single article row (use ``chain`` injection in tests)."""
    c = chain or _make_sentiment_chain(settings)
    return c.invoke(
        {
            "ticker": ticker.upper(),
            "title": title.strip() or "(no title)",
            "summary": (summary or "").strip() or "(no summary)",
        }
    )


def enrich_watchlist_dataframe_with_sentiment(
    df: pd.DataFrame,
    settings: Settings,
    *,
    chain=None,
) -> pd.DataFrame:
    """Add ``sentiment_*`` columns; reuse SQLite cache keyed by article id + ticker + model + prompt version."""
    if df.empty:
        return df
    out = df.copy()
    db_path = sentiment_db_path(settings)
    model = settings.ollama_model_classification
    pv = SENTIMENT_PROMPT_VERSION

    labels: list[str | None] = []
    confs: list[float | None] = []
    rats: list[str | None] = []

    for _, row in out.iterrows():
        aid = int(row.get("external_id", 0) or 0)
        sym = str(row.get("symbol_requested", "") or "").strip().upper()
        if not sym or aid == 0:
            labels.append(None)
            confs.append(None)
            rats.append(None)
            continue
        cached = get_cached_sentiment(
            db_path,
            article_id=aid,
            ticker=sym,
            model=model,
            prompt_version=pv,
        )
        if cached is not None:
            labels.append(cached.label)
            confs.append(cached.confidence)
            rats.append(cached.rationale)
            continue
        title = str(row.get("title", ""))
        summary = str(row.get("summary", ""))
        try:
            res = classify_article_sentiment(
                title=title,
                summary=summary,
                ticker=sym,
                settings=settings,
                chain=chain,
            )
        except Exception as exc:  # noqa: BLE001
            _LOGGER.warning(
                "Sentiment classify failed article_id=%s ticker=%s: %s",
                aid,
                sym,
                exc,
                exc_info=True,
            )
            labels.append(None)
            confs.append(None)
            rats.append(None)
            continue
        put_cached_sentiment(
            db_path,
            article_id=aid,
            ticker=sym,
            model=model,
            prompt_version=pv,
            result=res,
        )
        labels.append(res.label)
        confs.append(res.confidence)
        rats.append(res.rationale)

    out["sentiment_label"] = labels
    out["sentiment_confidence"] = confs
    out["sentiment_rationale"] = rats
    return out


def sentiment_cache_stats(path: Path) -> dict[str, int]:
    """Return row count in cache table (0 if DB missing)."""
    if not path.is_file():
        return {"rows": 0}
    conn = sqlite3.connect(path)
    try:
        _init_db(conn)
        n = conn.execute("SELECT COUNT(*) FROM article_sentiment").fetchone()[0]
        return {"rows": int(n)}
    finally:
        conn.close()
