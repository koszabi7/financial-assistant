"""Instagram-style scrollable news cards for Streamlit (HTML + escaped text)."""

from __future__ import annotations

import html
from typing import Any

import pandas as pd
import streamlit as st

from market_digest.preprocess import collapse_whitespace, strip_html_tags
from market_digest.text_snippet import (
    read_more_expand_fallback,
    sanitize_ai_card_display_text,
    split_sentences,
    strict_two_sentences,
    strip_light_markdown,
)

_FEED_STYLE = """
<style>
.news-feed-scroll {
  max-height: min(78vh, 720px);
  overflow-y: auto;
  overflow-x: hidden;
  padding: 6px 10px 20px 2px;
  scrollbar-width: thin;
}
.post-card {
  border-radius: 16px;
  border: 1px solid rgba(49, 51, 63, 0.12);
  background: rgba(250, 250, 250, 0.95);
  box-shadow: 0 1px 4px rgba(0, 0, 0, 0.06);
  padding: 16px 18px 14px 18px;
  margin-bottom: 14px;
}
.post-meta {
  font-size: 0.8rem;
  color: rgba(49, 51, 63, 0.65);
  margin-bottom: 8px;
  letter-spacing: 0.01em;
}
.post-body {
  font-size: 0.9rem;
  color: rgba(49, 51, 63, 0.88);
  line-height: 1.45;
  margin-bottom: 12px;
}
.post-footer {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px 12px;
  font-size: 0.82rem;
}
.post-link a {
  color: #0d6efd;
  text-decoration: none;
  font-weight: 500;
}
.post-link a:hover { text-decoration: underline; }
.badge {
  display: inline-block;
  padding: 3px 10px;
  border-radius: 999px;
  font-size: 0.72rem;
  font-weight: 600;
  background: rgba(13, 110, 253, 0.1);
  color: rgba(13, 110, 253, 0.95);
}
.sent-pill {
  display: inline-block;
  padding: 3px 10px;
  border-radius: 999px;
  font-size: 0.72rem;
  font-weight: 600;
}
.sent-positive { background: rgba(46, 125, 50, 0.12); color: #1b5e20; }
.sent-negative { background: rgba(198, 40, 40, 0.12); color: #b71c1c; }
.sent-neutral { background: rgba(97, 97, 97, 0.1); color: #424242; }
.post-readmore {
  margin-top: 10px;
  border-radius: 10px;
  padding: 2px 0 4px 0;
}
.post-readmore summary {
  cursor: pointer;
  color: #0d6efd;
  font-size: 0.84rem;
  font-weight: 600;
  user-select: none;
  list-style: none;
}
.post-readmore summary::-webkit-details-marker { display: none; }
.post-readmore .readmore-body {
  margin-top: 8px;
  font-size: 0.86rem;
  line-height: 1.45;
  color: rgba(49, 51, 63, 0.88);
}
</style>
"""


def _e(text: Any) -> str:
    return html.escape(str(text) if text is not None else "", quote=True)


def _fmt_ts(val: Any) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "—"
    try:
        ts = pd.Timestamp(val)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        else:
            ts = ts.tz_convert("UTC")
        return ts.strftime("%Y-%m-%d %H:%M UTC")
    except Exception:  # noqa: BLE001
        return html.escape(str(val), quote=True)


def read_more_allowed_for_sentiment(row: pd.Series, *, show_sentiment: bool) -> bool:
    """Watchlist-style feed: long *Read more* only when label is **positive** or **negative**."""
    if not show_sentiment:
        return True
    if "sentiment_label" not in row.index:
        return False
    lab = row.get("sentiment_label")
    if lab is None or (isinstance(lab, float) and pd.isna(lab)):
        return False
    return str(lab).strip().lower() in ("positive", "negative")


def _sentiment_class(label: str | None) -> str:
    if not label:
        return "sent-neutral"
    low = str(label).lower()
    if low == "positive":
        return "sent-positive"
    if low == "negative":
        return "sent-negative"
    return "sent-neutral"


def _one_card(row: pd.Series, *, show_sentiment: bool) -> str:
    raw_sum = str(row.get("summary", "") or "").strip()
    short_ai = row.get("card_summary_2") if "card_summary_2" in row.index else None
    long_ai = row.get("card_summary_10") if "card_summary_10" in row.index else None
    if short_ai is not None and not (isinstance(short_ai, float) and pd.isna(short_ai)) and str(short_ai).strip():
        blurb = sanitize_ai_card_display_text(str(short_ai).strip())
    else:
        blurb = strict_two_sentences(title="", summary=raw_sum)
    summary_block = f'<div class="post-body">{_e(blurb)}</div>'

    readmore_html = ""
    long_san = ""
    if long_ai is not None and not (isinstance(long_ai, float) and pd.isna(long_ai)) and str(long_ai).strip():
        long_san = sanitize_ai_card_display_text(str(long_ai).strip())

    if show_sentiment and read_more_allowed_for_sentiment(row, show_sentiment=True) and blurb:
        if not long_san.strip() or len(split_sentences(long_san)) < 3:
            long_san = read_more_expand_fallback(short=blurb, snippet=raw_sum)
        if long_san.strip():
            readmore_html = (
                f'<details class="post-readmore">'
                f'<summary>Read more</summary>'
                f'<div class="readmore-body">{_e(long_san)}</div>'
                f"</details>"
            )
    elif not show_sentiment and long_san.strip():
        readmore_html = (
            f'<details class="post-readmore">'
            f'<summary>Read more</summary>'
            f'<div class="readmore-body">{_e(long_san)}</div>'
            f"</details>"
        )
    source = _e(row.get("source", "") or "—")
    when = _fmt_ts(row.get("published_at"))
    url = row.get("url")
    href = str(url).strip() if url is not None and not (isinstance(url, float) and pd.isna(url)) else ""
    sym = row.get("symbol_requested")
    sym_s = ""
    if sym is not None and not (isinstance(sym, float) and pd.isna(sym)) and str(sym).strip():
        sym_s = f'<span class="badge">{_e(str(sym).strip().upper())}</span>'

    sent_html = ""
    if show_sentiment and "sentiment_label" in row.index:
        lab = row.get("sentiment_label")
        if lab is not None and not (isinstance(lab, float) and pd.isna(lab)):
            cls = _sentiment_class(str(lab))
            conf = row.get("sentiment_confidence")
            conf_s = ""
            if conf is not None and not (isinstance(conf, float) and pd.isna(conf)):
                try:
                    c = float(conf)
                    conf_s = f" · {c:.0%}" if 0 <= c <= 1 else f" · {c:.2f}"
                except (TypeError, ValueError):
                    pass
            rat = row.get("sentiment_rationale")
            rat_s = ""
            if rat is not None and not (isinstance(rat, float) and pd.isna(rat)) and str(rat).strip():
                rat_plain = sanitize_ai_card_display_text(str(rat).strip())
                rat_blurb = strict_two_sentences(title="", summary=rat_plain)
                rat_s = f'<div class="post-body" style="margin-top:6px;font-size:0.82rem;">{_e(rat_blurb)}</div>'
            sent_html = (
                f'<div style="margin-top:8px;"><span class="sent-pill {cls}">{_e(str(lab))}{conf_s}</span>'
                f"{rat_s}</div>"
            )

    link_html = ""
    if href:
        link_html = (
            f'<span class="post-link"><a href="{_e(href)}" target="_blank" rel="noopener noreferrer">'
            f"Open article →</a></span>"
        )

    return (
        f'<div class="post-card">'
        f'<div class="post-meta">{source} · {when}</div>'
        f"{summary_block}"
        f"{readmore_html}"
        f'<div class="post-footer">{sym_s}{link_html}</div>'
        f"{sent_html}"
        f"</div>"
    )


def render_news_feed(
    df: pd.DataFrame,
    *,
    max_rows: int = 250,
    show_sentiment: bool = False,
    empty_message: str = "No articles to show.",
) -> None:
    """Render a vertical scroll of rounded cards (markdown + HTML)."""
    st.markdown(_FEED_STYLE, unsafe_allow_html=True)
    if df is None or df.empty:
        st.info(empty_message)
        return
    n = len(df)
    show = df.copy()
    if "published_at" in show.columns and not show.empty:
        show["published_at"] = pd.to_datetime(show["published_at"], utc=True, errors="coerce")
        show = show.sort_values("published_at", ascending=False, na_position="last")
    show = show.head(max_rows)
    if n > max_rows:
        st.caption(f"Showing the **{max_rows}** most recent rows of **{n}** (scroll inside the feed).")
    inner = "".join(_one_card(show.iloc[i], show_sentiment=show_sentiment) for i in range(len(show)))
    st.markdown(f'<div class="news-feed-scroll">{inner}</div>', unsafe_allow_html=True)


def _parse_digest_bullets(markdown: str) -> list[tuple[str, str]]:
    """Split digest markdown into (section_heading, bullet_text) pairs."""
    entries: list[tuple[str, str]] = []
    section = "Digest"
    for raw in markdown.splitlines():
        line = raw.strip()
        if line.startswith("## "):
            section = line[3:].strip().lstrip("#").strip() or "Digest"
        elif line.startswith("### "):
            section = line[4:].strip() or "Digest"
        elif line.startswith("- "):
            body = line[2:].strip()
            if body:
                entries.append((section, body))
        elif line.startswith("* ") and not line.startswith("**"):
            body = line[2:].strip()
            if body:
                entries.append((section, body))
    return entries


def _digest_card_html(section: str, bullet: str) -> str:
    stripped = collapse_whitespace(strip_html_tags(strip_light_markdown(bullet)))
    blurb = strict_two_sentences(title="", summary=stripped)
    section_e = _e(section)
    return (
        f'<div class="post-card">'
        f'<div class="post-meta">{section_e} · Weekly digest</div>'
        f'<div class="post-body">{_e(blurb)}</div>'
        f"</div>"
    )


def render_digest_card_feed(markdown: str) -> None:
    """Render weekly digest bullets as the same rounded cards as news feeds."""
    st.markdown(_FEED_STYLE, unsafe_allow_html=True)
    if not (markdown or "").strip():
        st.info("Generate a digest first.")
        return
    entries = _parse_digest_bullets(markdown)
    if not entries:
        st.markdown(markdown)
        return
    inner = "".join(_digest_card_html(sec, bul) for sec, bul in entries)
    st.markdown(f'<div class="news-feed-scroll">{inner}</div>', unsafe_allow_html=True)
