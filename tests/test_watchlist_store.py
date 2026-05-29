from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from market_digest.watchlist_store import (
    WatchlistEntry,
    filter_company_news_for_watchlist,
    filter_dataframe_by_sentiment_labels,
    load_watchlist,
    merge_symbol_lists,
    save_watchlist,
    symbols_for_ingest,
)


def test_save_load_roundtrip(tmp_path: Path) -> None:
    p = tmp_path / "wl.json"
    entries = [
        WatchlistEntry(ticker="aapl", company_name="Apple Inc."),
        WatchlistEntry(ticker="MSFT"),
    ]
    save_watchlist(p, entries)
    out = load_watchlist(p)
    assert len(out) == 2
    assert out[0].ticker == "AAPL"
    assert out[1].company_name is None


def test_save_dedupes_tickers(tmp_path: Path) -> None:
    p = tmp_path / "wl.json"
    save_watchlist(
        p,
        [
            WatchlistEntry(ticker="NVDA"),
            WatchlistEntry(ticker="nvda", company_name="x"),
        ],
    )
    raw = load_watchlist(p)
    assert len(raw) == 1
    assert raw[0].ticker == "NVDA"


def test_merge_symbol_lists_order() -> None:
    assert merge_symbol_lists(["b", "a"], ["A", "c"]) == ["B", "A", "C"]


def test_filter_company_news() -> None:
    df = pd.DataFrame(
        {
            "symbol_requested": ["AAPL", "MSFT", "AAPL"],
            "title": list("abc"),
        }
    )
    out = filter_company_news_for_watchlist(df, ["aapl"])
    assert len(out) == 2


def test_symbols_for_ingest_order_and_unique() -> None:
    entries = [
        WatchlistEntry(ticker="ZZZ"),
        WatchlistEntry(ticker="aaa"),
        WatchlistEntry(ticker="AAA"),
    ]
    assert symbols_for_ingest(entries) == ["ZZZ", "AAA"]


def test_load_watchlist_invalid_json(tmp_path: Path) -> None:
    p = tmp_path / "bad.json"
    p.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="valid JSON"):
        load_watchlist(p)


def test_load_legacy_json_list(tmp_path: Path) -> None:
    p = tmp_path / "wl.json"
    p.write_text('["GOOG", {"ticker": "ibm", "company_name": null}]\n', encoding="utf-8")
    ent = load_watchlist(p)
    assert [e.ticker for e in ent] == ["GOOG", "IBM"]


def test_filter_by_sentiment_all_three_keeps_unlabeled() -> None:
    df = pd.DataFrame(
        {
            "sentiment_label": ["positive", "neutral", None, "negative"],
            "x": [1, 2, 3, 4],
        }
    )
    out = filter_dataframe_by_sentiment_labels(df, ["positive", "negative", "neutral"])
    assert len(out) == 4


def test_filter_by_sentiment_pos_neg_excludes_neutral_and_unlabeled() -> None:
    df = pd.DataFrame(
        {
            "sentiment_label": ["positive", "neutral", None, "Negative", "POSITIVE"],
            "x": list(range(5)),
        }
    )
    out = filter_dataframe_by_sentiment_labels(df, ["positive", "negative"])
    assert set(out["x"]) == {0, 3, 4}
    assert len(out) == 3


def test_filter_by_sentiment_neutral_only() -> None:
    df = pd.DataFrame({"sentiment_label": ["positive", "neutral", "neutral"], "x": [1, 2, 3]})
    out = filter_dataframe_by_sentiment_labels(df, ["neutral"])
    assert len(out) == 2
    assert set(out["x"]) == {2, 3}


def test_filter_by_sentiment_empty_labels_empty_df() -> None:
    df = pd.DataFrame({"sentiment_label": ["positive"], "x": [1]})
    out = filter_dataframe_by_sentiment_labels(df, [])
    assert len(out) == 0


def test_filter_by_sentiment_no_column_subset_returns_empty() -> None:
    df = pd.DataFrame({"x": [1, 2]})
    assert len(filter_dataframe_by_sentiment_labels(df, ["positive"])) == 0
    assert len(filter_dataframe_by_sentiment_labels(df, ["positive", "negative", "neutral"])) == 2
