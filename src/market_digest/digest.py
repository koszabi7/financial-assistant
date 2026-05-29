"""Phase 5: LangChain + Ollama weekly market digest (bounded context, fixed Markdown shape)."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from market_digest.config import Settings
from market_digest.errors import format_ollama_client_error

_LOGGER = logging.getLogger(__name__)

DIGEST_SYSTEM = """You are an editorial assistant summarizing recent **general financial market news**
(headlines and short snippets only). Your audience wants a quick, neutral read of themes in the reporting.

Rules:
- Output **only** valid Markdown (no preamble or postscript).
- Use **exactly** these three level-2 headings in this order (English):
  ## Primary themes
  ## Market drivers (factual)
  ## Open questions and uncertainties
- Under each heading use short bullet lists where helpful.
- Stay factual: summarize what the supplied bullets say journalists are covering.
- Do **not** give investment, trading, or tax advice. Do **not** predict prices or recommend buys/sells.
- Do **not** invent institutions, numbers, or events that are not implied by the supplied bullets.
- If the input is thin, say so briefly rather than speculating."""

DIGEST_HUMAN = """News window (UTC): **{window_label}**

Below are bullet points distilled from cached market-wide news rows (title + summary). Summarize them.

{corpus}"""


@dataclass
class CorpusPack:
    text: str
    articles_used: int
    articles_in_slice: int
    articles_total: int
    truncated_by_chars: bool


def build_market_corpus_bullets(
    market_df: pd.DataFrame,
    *,
    max_articles: int,
    max_chars: int,
) -> CorpusPack:
    """Turn the market-news DataFrame into a bounded bullet list for the LLM."""
    if market_df.empty:
        return CorpusPack(
            text="_No market articles in cache._",
            articles_used=0,
            articles_in_slice=0,
            articles_total=0,
            truncated_by_chars=False,
        )
    total_all = int(len(market_df))
    df = market_df.copy()
    if "importance_score" in df.columns and df["importance_score"].notna().any():
        df = df.sort_values("importance_score", ascending=False, kind="mergesort")
    elif "published_at" in df.columns:
        df = df.sort_values("published_at", ascending=False, kind="mergesort")
    df = df.head(int(max_articles))
    slice_n = int(len(df))
    lines: list[str] = []
    used = 0
    budget = int(max_chars)
    char_truncated = False
    for _, row in df.iterrows():
        title = str(row.get("title", "")).strip()
        summary = str(row.get("summary", "")).strip().replace("\n", " ")
        if len(summary) > 400:
            summary = summary[:397] + "..."
        src = str(row.get("source", "")).strip()
        ts = row.get("published_at")
        if pd.notna(ts):
            tss = pd.Timestamp(ts).tz_convert("UTC").strftime("%Y-%m-%d %H:%M UTC")
        else:
            tss = "?"
        line = f"- ({tss}, {src}) **{title}**: {summary}"
        sep = "\n" if lines else ""
        chunk = sep + line
        if len(chunk) > budget:
            char_truncated = True
            break
        lines.append(line)
        budget -= len(chunk)
        used += 1
    body = "\n".join(lines) if lines else "_No bullet lines fit the character budget._"
    return CorpusPack(
        text=body,
        articles_used=used,
        articles_in_slice=slice_n,
        articles_total=total_all,
        truncated_by_chars=char_truncated or used < slice_n,
    )


def _make_digest_chain(settings: Settings):
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", DIGEST_SYSTEM),
            ("human", DIGEST_HUMAN),
        ]
    )
    base = settings.ollama_base_url.rstrip("/")
    llm = ChatOllama(
        model=settings.ollama_model_digest,
        base_url=base,
        temperature=float(settings.ollama_digest_temperature),
    )
    return prompt | llm | StrOutputParser()


def generate_weekly_market_digest(
    settings: Settings,
    market_df: pd.DataFrame,
    *,
    window_label: str,
) -> str:
    """Run Ollama once over a bounded market-news corpus; returns Markdown."""
    pack = build_market_corpus_bullets(
        market_df,
        max_articles=settings.digest_max_articles,
        max_chars=settings.digest_max_chars,
    )
    if pack.articles_total == 0:
        return (
            "## Primary themes\n\n"
            "- No market articles in the cache for this window.\n\n"
            "## Market drivers (factual)\n\n"
            "- Not enough data to summarize.\n\n"
            "## Open questions and uncertainties\n\n"
            "- Not enough data to list.\n"
        )

    prefix_parts = []
    if (
        pack.articles_used < pack.articles_total
        or pack.articles_in_slice < pack.articles_total
        or pack.truncated_by_chars
    ):
        prefix_parts.append(
            f"_Showing **{pack.articles_used}** of **{pack.articles_total}** cached market articles "
            f"(row cap {settings.digest_max_articles}, char budget ~{settings.digest_max_chars}). "
            "Some rows may be omitted to fit the model context._"
        )
    corpus = "\n\n".join(prefix_parts + [pack.text]) if prefix_parts else pack.text

    chain = _make_digest_chain(settings)
    try:
        return str(chain.invoke({"corpus": corpus, "window_label": window_label})).strip()
    except Exception as exc:  # noqa: BLE001
        _LOGGER.warning("Weekly digest LLM call failed", exc_info=True)
        raise RuntimeError(format_ollama_client_error(exc)) from exc


UI_DIGEST_DISCLAIMER = (
    "**Disclaimer:** This digest is generated by a local language model from news snippets. "
    "It is for **informational purposes only**, may omit or mis-summarize details, and is **not** "
    "financial, investment, or trading advice."
)
