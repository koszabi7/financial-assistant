from __future__ import annotations

import pandas as pd

from market_digest.watchlist_tone import watchlist_tone_summary


def test_tone_summary_counts_and_ratio() -> None:
    df = pd.DataFrame(
        {
            "symbol_requested": ["AAPL", "AAPL", "AAPL", "MSFT", "MSFT"],
            "sentiment_label": ["positive", "negative", "neutral", "positive", "positive"],
        }
    )
    out = watchlist_tone_summary(df, ["AAPL", "MSFT"])
    a = out.loc[out["ticker"] == "AAPL"].iloc[0]
    assert a["positive"] == 1
    assert a["negative"] == 1
    assert a["neutral"] == 1
    assert a["pos_share"] == 0.5
    m = out.loc[out["ticker"] == "MSFT"].iloc[0]
    assert m["pos_share"] == 1.0


def test_tone_summary_only_neutral_nan_ratio() -> None:
    df = pd.DataFrame(
        {
            "symbol_requested": ["X", "X"],
            "sentiment_label": ["neutral", "neutral"],
        }
    )
    out = watchlist_tone_summary(df, ["X"])
    assert pd.isna(out.iloc[0]["pos_share"])


def test_tone_summary_unlabeled() -> None:
    df = pd.DataFrame({"symbol_requested": ["Z"], "sentiment_label": [None]})
    out = watchlist_tone_summary(df, ["Z"])
    assert out.iloc[0]["unlabeled"] == 1
    assert pd.isna(out.iloc[0]["pos_share"])
