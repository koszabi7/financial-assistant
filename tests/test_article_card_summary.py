from __future__ import annotations

import pandas as pd

from market_digest.config import Settings
from market_digest.article_card_summary import (
    CARD_FULL_ARTICLE_PROMPT_VERSION,
    CARD_SUMMARY_PROMPT_VERSION,
    CardSummaryResult,
    count_nonempty_card_shorts,
    count_rows_eligible_for_polar_card_summary,
    enrich_dataframe_with_card_summaries,
    get_cached_card_summary,
    put_cached_card_summary,
    card_summary_cache_stats,
    card_summary_db_path,
)


def _settings(cache_dir) -> Settings:
    return Settings(finnhub_api_key="x", cache_dir=cache_dir)


def test_card_summary_cache_roundtrip(tmp_path) -> None:
    s = _settings(tmp_path)
    db = card_summary_db_path(s)
    assert not db.is_file()
    assert card_summary_cache_stats(db)["rows"] == 0
    assert (
        get_cached_card_summary(
            db,
            article_id=7,
            symbol_key="ceg",
            model="m1",
            prompt_version="1",
        )
        is None
    )

    put_cached_card_summary(
        db,
        article_id=7,
        symbol_key="ceg",
        model="m1",
        prompt_version="1",
        result=CardSummaryResult(
            summary_short="One. Two.",
            summary_long="A. B. C.",
        ),
    )
    got = get_cached_card_summary(
        db,
        article_id=7,
        symbol_key="CEG",
        model="m1",
        prompt_version="1",
    )
    assert got is not None
    assert got.summary_short == "One. Two."
    assert got.summary_long == "A. B. C."
    assert card_summary_cache_stats(db)["rows"] == 1


def test_enrich_dataframe_with_mock_chain(tmp_path) -> None:
    s = _settings(tmp_path)
    db = card_summary_db_path(s)

    class _Chain:
        def invoke(self, payload: dict) -> CardSummaryResult:
            assert "title" in payload and "summary" in payload
            return CardSummaryResult(
                summary_short="Short one. Short two.",
                summary_long="Long sentence one. Long sentence two.",
            )

    df = pd.DataFrame(
        [
            {
                "external_id": 101,
                "symbol_requested": "XOM",
                "title": "Headline here",
                "summary": "Body text.",
            },
        ]
    )
    out = enrich_dataframe_with_card_summaries(df, s, chain=_Chain())
    assert out.iloc[0]["card_summary_2"] == "Short one. Short two."
    assert "Long sentence" in str(out.iloc[0]["card_summary_10"])
    cached = get_cached_card_summary(
        db,
        article_id=101,
        symbol_key="XOM",
        model=s.ollama_model_classification,
        prompt_version=CARD_SUMMARY_PROMPT_VERSION,
    )
    assert cached is not None
    assert cached.summary_short.startswith("Short one")


def test_enrich_calls_on_progress(tmp_path) -> None:
    s = _settings(tmp_path)

    class _Chain:
        def invoke(self, _payload: dict) -> CardSummaryResult:
            return CardSummaryResult(summary_short="A. B.", summary_long="L.")

    df = pd.DataFrame(
        [
            {"external_id": 1, "symbol_requested": "A", "title": "t", "summary": "s"},
            {"external_id": 2, "symbol_requested": "B", "title": "t2", "summary": "s2"},
        ]
    )
    seen: list[tuple[int, int]] = []

    def _on(done: int, total: int) -> None:
        seen.append((done, total))

    enrich_dataframe_with_card_summaries(df, s, chain=_Chain(), on_progress=_on)
    assert seen == [(1, 2), (2, 2)]


def test_enrich_handles_na_external_id(tmp_path) -> None:
    s = _settings(tmp_path)

    class _Bad:
        def invoke(self, _payload: dict) -> CardSummaryResult:  # pragma: no cover
            raise AssertionError("must not call model when id is NA")

    df = pd.DataFrame(
        [
            {
                "external_id": pd.NA,
                "symbol_requested": "AAPL",
                "title": "t",
                "summary": "s",
            },
        ]
    )
    out = enrich_dataframe_with_card_summaries(df, s, chain=_Bad())
    assert pd.isna(out.iloc[0]["card_summary_2"])
    assert pd.isna(out.iloc[0]["card_summary_10"])


def test_count_nonempty_card_shorts() -> None:
    df = pd.DataFrame(
        {
            "card_summary_2": ["A. B.", None, "", float("nan")],
        }
    )
    assert count_nonempty_card_shorts(df) == 1


def test_count_rows_eligible_for_polar_card_summary() -> None:
    assert count_rows_eligible_for_polar_card_summary(pd.DataFrame()) == 0
    df_no_col = pd.DataFrame([{"x": 1}])
    assert count_rows_eligible_for_polar_card_summary(df_no_col) == 0
    df = pd.DataFrame(
        {
            "sentiment_label": ["positive", "neutral", None, "Negative", float("nan")],
        }
    )
    assert count_rows_eligible_for_polar_card_summary(df) == 2


def test_enrich_polar_only_skips_all_without_sentiment_column(tmp_path) -> None:
    s = _settings(tmp_path)

    class _No:
        def invoke(self, _payload: dict) -> CardSummaryResult:  # pragma: no cover
            raise AssertionError("model must not run without sentiment labels")

    df = pd.DataFrame(
        [{"external_id": 9, "symbol_requested": "ZZ", "title": "t", "summary": "body"}]
    )
    out = enrich_dataframe_with_card_summaries(df, s, chain=_No(), summarize_only_polar_sentiment=True)
    assert pd.isna(out.iloc[0]["card_summary_2"])


def test_enrich_polar_only_skips_neutral_and_unlabeled(tmp_path) -> None:
    s = _settings(tmp_path)
    calls: list[int] = []

    class _Chain:
        def invoke(self, _payload: dict) -> CardSummaryResult:
            calls.append(1)
            return CardSummaryResult(summary_short="A. B.", summary_long="L.")

    df = pd.DataFrame(
        [
            {
                "external_id": 1,
                "symbol_requested": "A",
                "title": "a",
                "summary": "s",
                "sentiment_label": "positive",
            },
            {
                "external_id": 2,
                "symbol_requested": "B",
                "title": "b",
                "summary": "s",
                "sentiment_label": "neutral",
            },
            {
                "external_id": 3,
                "symbol_requested": "C",
                "title": "c",
                "summary": "s",
                "sentiment_label": "negative",
            },
            {
                "external_id": 4,
                "symbol_requested": "D",
                "title": "d",
                "summary": "s",
                "sentiment_label": float("nan"),
            },
        ]
    )
    out = enrich_dataframe_with_card_summaries(df, s, chain=_Chain(), summarize_only_polar_sentiment=True)
    assert len(calls) == 2
    assert str(out.iloc[0]["card_summary_2"]).startswith("A.")
    assert pd.isna(out.iloc[1]["card_summary_2"])
    assert str(out.iloc[2]["card_summary_2"]).startswith("A.")
    assert pd.isna(out.iloc[3]["card_summary_2"])


def test_enrich_skips_zero_external_id(tmp_path) -> None:
    s = _settings(tmp_path)

    class _Chain:
        def invoke(self, _payload: dict) -> CardSummaryResult:  # pragma: no cover
            raise AssertionError("should not call chain for missing id")

    df = pd.DataFrame(
        [
            {
                "external_id": 0,
                "symbol_requested": "A",
                "title": "t",
                "summary": "s",
            },
        ]
    )
    out = enrich_dataframe_with_card_summaries(df, s, chain=_Chain())
    assert pd.isna(out.iloc[0]["card_summary_2"])
    assert pd.isna(out.iloc[0]["card_summary_10"])


def test_enrich_polar_full_article_uses_fetch_and_cache_suffix(tmp_path) -> None:
    s = _settings(tmp_path)
    db = card_summary_db_path(s)
    pv_fa = f"{CARD_SUMMARY_PROMPT_VERSION}|fa{CARD_FULL_ARTICLE_PROMPT_VERSION}"

    def _fetch(url: str, _settings) -> str:
        assert url == "https://example.com/a"
        return "First paragraph about the deal. Second paragraph with numbers 42."

    class _Snippet:
        def invoke(self, payload: dict) -> CardSummaryResult:  # pragma: no cover
            raise AssertionError("snippet chain must not run when body is non-empty")

    class _Full:
        def invoke(self, payload: dict) -> CardSummaryResult:
            assert "article_body" in payload
            assert "42" in payload["article_body"]
            return CardSummaryResult(
                summary_short="FA one. FA two.",
                summary_long="FA long one. FA long two. FA long three. FA long four.",
            )

    df = pd.DataFrame(
        [
            {
                "external_id": 501,
                "symbol_requested": "CVX",
                "title": "Deal announced",
                "summary": "Short snippet.",
                "sentiment_label": "positive",
                "url": "https://example.com/a",
            },
        ]
    )
    out = enrich_dataframe_with_card_summaries(
        df,
        s,
        chain=_Snippet(),
        full_article_chain=_Full(),
        summarize_only_polar_sentiment=True,
        use_full_article_for_polar=True,
        fetch_full_article_text=_fetch,
    )
    assert out.iloc[0]["card_summary_2"] == "FA one. FA two."
    cached = get_cached_card_summary(
        db,
        article_id=501,
        symbol_key="CVX",
        model=s.ollama_model_classification,
        prompt_version=pv_fa,
    )
    assert cached is not None
    assert cached.summary_short.startswith("FA one")


def test_use_full_article_flag_ignored_without_polar_mode(tmp_path) -> None:
    s = _settings(tmp_path)
    db = card_summary_db_path(s)
    calls: list[str] = []

    class _Chain:
        def invoke(self, payload: dict) -> CardSummaryResult:
            calls.append("snippet")
            assert "summary" in payload
            return CardSummaryResult(summary_short="S. T.", summary_long="L.")

    df = pd.DataFrame(
        [
            {
                "external_id": 9,
                "symbol_requested": "X",
                "title": "t",
                "summary": "body",
                "sentiment_label": "positive",
                "url": "https://example.com/x",
            },
        ]
    )

    def _fetch(_url: str, _settings) -> str:  # pragma: no cover
        raise AssertionError("fetch must not run when not in polar-only full-article path")

    out = enrich_dataframe_with_card_summaries(
        df,
        s,
        chain=_Chain(),
        summarize_only_polar_sentiment=False,
        use_full_article_for_polar=True,
        fetch_full_article_text=_fetch,
    )
    assert calls == ["snippet"]
    assert out.iloc[0]["card_summary_2"] == "S. T."
    cached = get_cached_card_summary(
        db,
        article_id=9,
        symbol_key="X",
        model=s.ollama_model_classification,
        prompt_version=CARD_SUMMARY_PROMPT_VERSION,
    )
    assert cached is not None


def test_enrich_polar_full_article_falls_back_to_snippet_when_fetch_empty(tmp_path) -> None:
    s = _settings(tmp_path)

    class _Full:
        def invoke(self, _payload: dict) -> CardSummaryResult:  # pragma: no cover
            raise AssertionError("full chain must not run when body empty")

    class _Snip:
        def invoke(self, payload: dict) -> CardSummaryResult:
            assert "summary" in payload
            return CardSummaryResult(summary_short="FB. FB.", summary_long="Long.")

    df = pd.DataFrame(
        [
            {
                "external_id": 77,
                "symbol_requested": "M",
                "title": "t",
                "summary": "snip",
                "sentiment_label": "negative",
                "url": "https://example.com/z",
            },
        ]
    )
    out = enrich_dataframe_with_card_summaries(
        df,
        s,
        chain=_Snip(),
        full_article_chain=_Full(),
        summarize_only_polar_sentiment=True,
        use_full_article_for_polar=True,
        fetch_full_article_text=lambda _u, _s: "",
    )
    assert out.iloc[0]["card_summary_2"] == "FB. FB."
