from __future__ import annotations

from market_digest.text_snippet import (
    read_more_expand_fallback,
    sanitize_ai_card_display_text,
    split_sentences,
    strict_two_sentences,
    strip_light_markdown,
)


def test_split_sentences_basic() -> None:
    s = split_sentences("First. Second! Third?")
    assert len(s) == 3


def test_strict_two_takes_first_two_from_body() -> None:
    text = "Alpha. Beta. Gamma."
    out = strict_two_sentences(title="", summary=text)
    assert "Alpha." in out
    assert "Beta." in out
    assert "Gamma" not in out


def test_strict_two_merges_title_when_distinct() -> None:
    out = strict_two_sentences(title="Headline here", summary="Only one sentence in body.")
    assert out.count(".") >= 2


def test_strict_two_single_long_clause_splits() -> None:
    long = "word " * 40
    out = strict_two_sentences(title="", summary=long)
    assert "." in out
    assert out.count(".") >= 2


def test_strip_light_markdown_bold_and_link() -> None:
    t = strip_light_markdown("See [Fed](https://x) **hikes** rates.")
    assert "[" not in t
    assert "**" not in t
    assert "Fed" in t


def test_sanitize_ai_card_strips_json_schema_leak() -> None:
    raw = (
        'Intro sentence. {"type":"string","description":"At most 10 sentences."} '
        "Second sentence here."
    )
    out = sanitize_ai_card_display_text(raw)
    assert "{" not in out
    assert "Intro sentence" in out
    assert "Second sentence" in out


def test_read_more_expand_fallback_min_length() -> None:
    s = read_more_expand_fallback(
        short="First idea here. Second idea follows.",
        snippet="Third detail in snippet. Fourth detail also.",
        min_sentences=4,
        max_sentences=10,
    )
    assert len(split_sentences(s)) >= 4
