"""AI card copy for news feeds: two-sentence preview + optional long read (Ollama + SQLite cache)."""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

from market_digest.config import Settings
from market_digest.full_article_fetch import fetch_article_plain_text
from market_digest.text_snippet import sanitize_ai_card_display_text

_LOGGER = logging.getLogger(__name__)

CARD_SUMMARY_PROMPT_VERSION = "2"
CARD_FULL_ARTICLE_PROMPT_VERSION = "1"

CARD_SUMMARY_SYSTEM = """You write **neutral news summaries** for a reader who already sees the headline elsewhere in the UI.

Rules:
- Use **only** the supplied headline and snippet as factual sources. Do not invent quotes, numbers, or events.
- **Do not** begin ``summary_short`` by repeating or lightly rephrasing the headline as the opening words (avoid echoing the headline at the start).
- ``summary_short``: **exactly two sentences**, concise, plain language.
- ``summary_long``: **four to ten separate sentences** in flowing prose (not a bullet list). Draw extra context **only** from the snippet: actors, timing, drivers, and caveats already implied there. Do **not** output JSON, HTML, markdown headings, code fences, or schema-like text. Do **not** paste API or tool descriptions.
- If the snippet is too thin, say so across a few short sentences within the limits above."""

CARD_SUMMARY_HUMAN = """Headline (context — do **not** open ``summary_short`` by echoing this line):
{title}

Snippet:
{summary}

Return only the two structured text fields as instructed."""

CARD_FULL_ARTICLE_SYSTEM = """You write **neutral news summaries** for a reader who already sees the headline elsewhere in the UI.

Rules:
- Use **only** the supplied headline and **extracted article text** as factual sources. Do not invent quotes, numbers, or events.
- **Do not** begin ``summary_short`` by repeating or lightly rephrasing the headline as the opening words.
- ``summary_short``: **exactly two sentences**, concise, plain language.
- ``summary_long``: **four to ten separate sentences** in flowing prose. Prefer concrete detail present in the article (who, what, when, drivers, caveats). Do **not** output JSON, HTML, markdown headings, code fences, or schema-like text.
- If the article text is thin or unclear, say so briefly while staying within the limits above."""

CARD_FULL_ARTICLE_HUMAN = """Headline (context — do **not** open ``summary_short`` by echoing this line):
{title}

Article text (may be truncated for context limits):
{article_body}

Return only the two structured text fields as instructed."""

UI_CARD_SUMMARY_DISCLAIMER = (
    "**Note:** Short and long blurbs are **model-generated** from the headline and snippet only; "
    "they may omit nuance and are **not** advice."
)

UI_CARD_FULL_ARTICLE_DISCLAIMER = (
    "**Full-article mode** loads publisher URLs with **Selenium** (optional install). "
    "Respect site terms, expect **slower** runs, and some sites may **block** automation; "
    "when extraction fails, summaries fall back to the Finnhub **snippet** only."
)


class CardSummaryResult(BaseModel):
    summary_short: str = Field(max_length=1200, description="Two plain sentences.")
    summary_long: str = Field(
        max_length=8000,
        description="Four to ten plain sentences; no markup or machine-readable schema.",
    )


def card_summary_db_path(settings: Settings) -> Path:
    return Path(settings.cache_dir) / "article_card_summary.sqlite"


def _init_db(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS article_card_summary (
            article_id INTEGER NOT NULL,
            symbol_key TEXT NOT NULL,
            model TEXT NOT NULL,
            prompt_version TEXT NOT NULL,
            summary_short TEXT NOT NULL,
            summary_long TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (article_id, symbol_key, model, prompt_version)
        )
        """
    )
    conn.commit()


def get_cached_card_summary(
    path: Path,
    *,
    article_id: int,
    symbol_key: str,
    model: str,
    prompt_version: str,
) -> CardSummaryResult | None:
    if not path.is_file():
        return None
    sk = (symbol_key or "").strip().upper()
    conn = sqlite3.connect(path)
    try:
        _init_db(conn)
        cur = conn.execute(
            """
            SELECT summary_short, summary_long FROM article_card_summary
            WHERE article_id = ? AND symbol_key = ? AND model = ? AND prompt_version = ?
            """,
            (article_id, sk, model, prompt_version),
        )
        row = cur.fetchone()
        if row is None:
            return None
        short, long = row
        short = sanitize_ai_card_display_text(short)
        long = sanitize_ai_card_display_text(long)
        if not short:
            return None
        return CardSummaryResult(summary_short=short, summary_long=long)
    finally:
        conn.close()


def put_cached_card_summary(
    path: Path,
    *,
    article_id: int,
    symbol_key: str,
    model: str,
    prompt_version: str,
    result: CardSummaryResult,
) -> None:
    result = CardSummaryResult(
        summary_short=sanitize_ai_card_display_text(result.summary_short),
        summary_long=sanitize_ai_card_display_text(result.summary_long),
    )
    if not result.summary_short.strip():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    sk = (symbol_key or "").strip().upper()
    conn = sqlite3.connect(path)
    try:
        _init_db(conn)
        ts = datetime.now(timezone.utc).isoformat()
        conn.execute(
            """
            INSERT INTO article_card_summary
            (article_id, symbol_key, model, prompt_version, summary_short, summary_long, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(article_id, symbol_key, model, prompt_version) DO UPDATE SET
                summary_short = excluded.summary_short,
                summary_long = excluded.summary_long,
                updated_at = excluded.updated_at
            """,
            (
                article_id,
                sk,
                model,
                prompt_version,
                result.summary_short,
                result.summary_long,
                ts,
            ),
        )
        conn.commit()
    finally:
        conn.close()


def _make_card_summary_chain(settings: Settings):
    llm = ChatOllama(
        model=settings.ollama_model_classification,
        base_url=settings.ollama_base_url.rstrip("/"),
        temperature=float(settings.ollama_card_summary_temperature),
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", CARD_SUMMARY_SYSTEM),
            ("human", CARD_SUMMARY_HUMAN),
        ]
    )
    structured = llm.with_structured_output(
        CardSummaryResult,
        method=settings.ollama_card_summary_structured_method,
    )
    return prompt | structured


def _make_full_article_summary_chain(settings: Settings):
    llm = ChatOllama(
        model=settings.ollama_model_classification,
        base_url=settings.ollama_base_url.rstrip("/"),
        temperature=float(settings.ollama_card_summary_temperature),
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", CARD_FULL_ARTICLE_SYSTEM),
            ("human", CARD_FULL_ARTICLE_HUMAN),
        ]
    )
    structured = llm.with_structured_output(
        CardSummaryResult,
        method=settings.ollama_card_summary_structured_method,
    )
    return prompt | structured


def _safe_external_article_id(row: pd.Series) -> int:
    """Finnhub article id for caching; 0 means skip (missing/invalid)."""
    v = row.get("external_id", None)
    if v is None:
        return 0
    try:
        if pd.isna(v):
            return 0
    except TypeError:
        return 0
    try:
        n = int(v)
    except (TypeError, ValueError, OverflowError):
        return 0
    return n if n > 0 else 0


def _skip_card_summary_for_sentiment(row: pd.Series, *, summarize_only_polar_sentiment: bool) -> bool:
    """When polar-only mode: skip until ``sentiment_label`` exists; then only **positive** / **negative** rows."""
    if not summarize_only_polar_sentiment:
        return False
    if "sentiment_label" not in row.index:
        return True
    lab = row.get("sentiment_label")
    if lab is None or (isinstance(lab, float) and pd.isna(lab)):
        return True
    return str(lab).strip().lower() not in ("positive", "negative")


def summarize_one_article(
    *,
    title: str,
    summary: str,
    settings: Settings,
    chain=None,
) -> CardSummaryResult:
    c = chain or _make_card_summary_chain(settings)
    return c.invoke(
        {
            "title": (title or "").strip() or "(no headline)",
            "summary": (summary or "").strip() or "(no snippet)",
        }
    )


def summarize_one_article_full(
    *,
    title: str,
    article_body: str,
    settings: Settings,
    chain=None,
) -> CardSummaryResult:
    c = chain or _make_full_article_summary_chain(settings)
    return c.invoke(
        {
            "title": (title or "").strip() or "(no headline)",
            "article_body": (article_body or "").strip() or "(no article text)",
        }
    )


def count_nonempty_card_shorts(df: pd.DataFrame) -> int:
    """Rows where ``card_summary_2`` is present and non-blank (for UI feedback)."""
    if df.empty or "card_summary_2" not in df.columns:
        return 0
    n = 0
    for v in df["card_summary_2"]:
        if v is None or (isinstance(v, float) and pd.isna(v)):
            continue
        if str(v).strip():
            n += 1
    return n


def count_rows_eligible_for_polar_card_summary(df: pd.DataFrame) -> int:
    """Rows that would be summarized when ``summarize_only_polar_sentiment`` is True.

    Requires a ``sentiment_label`` column (run watchlist sentiment first). Otherwise returns **0**.
    """
    if df.empty:
        return 0
    if "sentiment_label" not in df.columns:
        return 0
    n = 0
    for lab in df["sentiment_label"]:
        if lab is None or (isinstance(lab, float) and pd.isna(lab)):
            continue
        if str(lab).strip().lower() in ("positive", "negative"):
            n += 1
    return n


def enrich_dataframe_with_card_summaries(
    df: pd.DataFrame,
    settings: Settings,
    *,
    chain=None,
    full_article_chain=None,
    on_progress: Callable[[int, int], None] | None = None,
    summarize_only_polar_sentiment: bool = False,
    use_full_article_for_polar: bool = False,
    fetch_full_article_text: Callable[[str, Settings], str] | None = None,
) -> pd.DataFrame:
    """Add ``card_summary_2`` and ``card_summary_10`` columns; SQLite cache per article + symbol scope.

    If ``on_progress`` is set, it is invoked as ``on_progress(done, total)`` after each row is
    processed (``done`` is 1-based, up to ``total``), including skips and cache hits.

    If ``summarize_only_polar_sentiment`` is True, rows without a ``sentiment_label`` column, with null
    labels, or labeled **neutral**, are skipped (no cache read, no model). **Positive** and **negative**
    rows are summarized. Run watchlist sentiment first so the column exists.

    If ``use_full_article_for_polar`` is True **and** polar-only mode is on, **positive** / **negative**
    rows with a valid ``url`` attempt to load the page (Selenium + trafilatura when optional deps are
    installed) and summarize from extracted text. Cache keys use a distinct ``prompt_version`` suffix
    so snippet-based results are not reused. Empty extraction falls back to headline + Finnhub snippet.
    ``fetch_full_article_text`` overrides the default fetcher (for tests).
    """
    if df.empty:
        return df
    out = df.copy()
    db_path = card_summary_db_path(settings)
    model = settings.ollama_model_classification
    pv = CARD_SUMMARY_PROMPT_VERSION
    n_total = len(out)
    fetcher = fetch_full_article_text or fetch_article_plain_text
    snippet_chain = chain or _make_card_summary_chain(settings)
    fa_chain = full_article_chain or _make_full_article_summary_chain(settings)

    shorts: list[str | None] = []
    longs: list[str | None] = []

    for i, (_, row) in enumerate(out.iterrows()):
        row_short: str | None = None
        row_long: str | None = None

        if _skip_card_summary_for_sentiment(row, summarize_only_polar_sentiment=summarize_only_polar_sentiment):
            shorts.append(row_short)
            longs.append(row_long)
            if on_progress is not None:
                on_progress(i + 1, n_total)
            continue

        aid = _safe_external_article_id(row)
        sym_raw = row.get("symbol_requested", "")
        if sym_raw is None or (isinstance(sym_raw, float) and pd.isna(sym_raw)):
            sk = ""
        else:
            sk = str(sym_raw).strip().upper()

        use_full_path = bool(
            use_full_article_for_polar
            and summarize_only_polar_sentiment
            and not _skip_card_summary_for_sentiment(row, summarize_only_polar_sentiment=True)
        )
        pv_row = f"{pv}|fa{CARD_FULL_ARTICLE_PROMPT_VERSION}" if use_full_path else pv

        if aid != 0:
            cached = get_cached_card_summary(
                db_path,
                article_id=aid,
                symbol_key=sk,
                model=model,
                prompt_version=pv_row,
            )
            if cached is not None:
                row_short = (cached.summary_short or "").strip() or None
                row_long = (cached.summary_long or "").strip() or None
            else:
                title = str(row.get("title", ""))
                summary = str(row.get("summary", ""))
                try:
                    if use_full_path:
                        url = row.get("url", "")
                        if url is None or (isinstance(url, float) and pd.isna(url)):
                            url_s = ""
                        else:
                            url_s = str(url).strip()
                        body = fetcher(url_s, settings).strip() if url_s else ""
                        if body:
                            res = summarize_one_article_full(
                                title=title,
                                article_body=body,
                                settings=settings,
                                chain=fa_chain,
                            )
                        else:
                            res = summarize_one_article(
                                title=title,
                                summary=summary,
                                settings=settings,
                                chain=snippet_chain,
                            )
                    else:
                        res = summarize_one_article(
                            title=title,
                            summary=summary,
                            settings=settings,
                            chain=snippet_chain,
                        )
                except Exception as exc:  # noqa: BLE001
                    _LOGGER.warning("Card summary failed article_id=%s: %s", aid, exc, exc_info=True)
                else:
                    if res is None:
                        _LOGGER.warning(
                            "Card summary model returned None (structured parse failed?) article_id=%s",
                            aid,
                        )
                    else:
                        row_short = sanitize_ai_card_display_text((res.summary_short or "")).strip() or None
                        row_long = sanitize_ai_card_display_text((res.summary_long or "")).strip() or None
                        if row_short is None and row_long is None:
                            _LOGGER.warning(
                                "Card summary returned empty strings article_id=%s; not caching.",
                                aid,
                            )
                        elif row_short is None:
                            _LOGGER.warning(
                                "Card summary missing short text article_id=%s; not caching.",
                                aid,
                            )
                        else:
                            res_norm = CardSummaryResult(
                                summary_short=row_short,
                                summary_long=row_long or "",
                            )
                            put_cached_card_summary(
                                db_path,
                                article_id=aid,
                                symbol_key=sk,
                                model=model,
                                prompt_version=pv_row,
                                result=res_norm,
                            )
                            row_long = res_norm.summary_long.strip() or None

        shorts.append(row_short)
        longs.append(row_long)
        if on_progress is not None:
            on_progress(i + 1, n_total)

    out["card_summary_2"] = shorts
    out["card_summary_10"] = longs
    return out


def card_summary_cache_stats(path: Path) -> dict[str, int]:
    if not path.is_file():
        return {"rows": 0}
    conn = sqlite3.connect(path)
    try:
        _init_db(conn)
        n = conn.execute("SELECT COUNT(*) FROM article_card_summary").fetchone()[0]
        return {"rows": int(n)}
    finally:
        conn.close()
