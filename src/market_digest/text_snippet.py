"""Fixed-shape text snippets for UI (e.g. exactly two sentences, no network calls)."""

from __future__ import annotations

import re

from market_digest.preprocess import collapse_whitespace, strip_html_tags

_SENT_BOUNDARY = re.compile(r"(?<=[.!?])\s+")
_JSON_SCHEMA_BLOB = re.compile(
    r"\{[^{}]{0,400}?(?:\"type\"|\"description\")[^{}]{0,400}?(?:\"type\"|\"description\")[^{}]{0,400}?\}",
    re.DOTALL | re.IGNORECASE,
)
_MD_BOLD = re.compile(r"\*\*([^*]+)\*\*")
_MD_INLINE = re.compile(r"`([^`]+)`")
_MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")


def strip_light_markdown(text: str) -> str:
    """Remove common Markdown tokens for plain-text display."""
    t = str(text or "")
    t = _MD_LINK.sub(r"\1", t)
    t = _MD_BOLD.sub(r"\1", t)
    t = _MD_INLINE.sub(r"\1", t)
    t = re.sub(r"(?<!\*)\*(?!\*)([^*]+)(?<!\*)\*(?!\*)", r"\1", t)
    return t


def split_sentences(text: str) -> list[str]:
    """Split on . ? ! followed by whitespace; each piece ends with punctuation."""
    t = collapse_whitespace(strip_html_tags(text))
    if not t:
        return []
    parts = _SENT_BOUNDARY.split(t)
    out: list[str] = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if not re.search(r"[.!?]$", p):
            p += "."
        out.append(p)
    return out


def sanitize_ai_card_display_text(text: str) -> str:
    """Strip markup/HTML and model-echoed JSON schema blobs from card copy."""
    t = collapse_whitespace(strip_html_tags(strip_light_markdown(str(text or ""))))
    t = _JSON_SCHEMA_BLOB.sub(" ", t)
    t = collapse_whitespace(t)
    return t.strip()


def read_more_expand_fallback(
    *,
    short: str,
    snippet: str,
    min_sentences: int = 4,
    max_sentences: int = 10,
) -> str:
    """Build a longer read from AI short + Finnhub snippet when ``summary_long`` is missing or thin."""
    short_t = sanitize_ai_card_display_text(short)
    snip_t = sanitize_ai_card_display_text(snippet)
    pool = split_sentences(short_t) + split_sentences(snip_t)
    out: list[str] = []
    seen: set[str] = set()
    for s in pool:
        key = s[:120].lower().strip()
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(s)
        if len(out) >= max_sentences:
            break
    pad: tuple[str, ...] = (
        "Additional figures, quotes, and risk factors are often in the publisher's full article.",
        "Sector peers and regulatory angles are typically developed further in the source text.",
        "Time horizon, guidance, and analyst reactions may appear only in the linked piece.",
    )
    pi = 0
    while len(out) < min_sentences and len(out) < max_sentences and pi < len(pad) * 3:
        bit = pad[pi % len(pad)]
        pi += 1
        k = bit[:100].lower()
        if k in seen:
            continue
        seen.add(k)
        out.append(bit)
    if not out:
        return short_t[:4000] if short_t else snip_t[:4000]
    return " ".join(out[:max_sentences]).strip()


def strict_two_sentences(*, title: str = "", summary: str = "") -> str:
    """Return **exactly two sentences** built from headline + body (extractive).

    Sentences are taken from cleaned ``title`` and ``summary`` (Finnhub snippet,
    digest bullet, etc.). If fewer than two sentences exist, a short neutral
    second line is added so the UI always shows two sentences per card.
    """
    title_t = collapse_whitespace(strip_html_tags(str(title or "")))
    body_t = collapse_whitespace(strip_html_tags(strip_light_markdown(str(summary or ""))))

    if body_t and title_t:
        tl = title_t.lower()
        bl = body_t.lower()
        prefix = tl[: min(24, len(tl))]
        if bl.startswith(tl) or (prefix and bl[: min(120, len(bl))].startswith(prefix)):
            combined = body_t
        else:
            combined = f"{title_t.rstrip('.!?')}. {body_t}"
    elif body_t:
        combined = body_t
    else:
        combined = title_t

    if not combined:
        return (
            "No summary text is available for this item. "
            "Open the article or review the cached feed for more detail."
        )

    sentences = split_sentences(combined)
    if len(sentences) >= 2:
        return f"{sentences[0]} {sentences[1]}".strip()

    if len(sentences) == 1:
        first = sentences[0]
        if title_t and body_t and title_t not in first:
            second = title_t if title_t.endswith((".", "?", "!")) else f"{title_t}."
            if second.rstrip(".!?").lower() != first.rstrip(".!?").lower():
                return f"{first} {second}".strip()
        return f"{first} More detail is in the full article text and link.".strip()

    if len(combined) > 120:
        mid = combined.rfind(" ", 40, 100)
        if mid == -1:
            mid = 80
        a = combined[:mid].strip() + "."
        b = combined[mid:].strip()
        if not re.search(r"[.!?]$", b):
            b += "."
        return f"{a} {b}".strip()

    return f"{combined}. See the source for additional context.".strip()
