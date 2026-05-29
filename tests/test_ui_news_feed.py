from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
_APP = _ROOT / "app"
if str(_APP) not in sys.path:
    sys.path.insert(0, str(_APP))

from ui_news_feed import read_more_allowed_for_sentiment  # noqa: E402


def test_read_more_when_no_sentiment_column() -> None:
    row = pd.Series({"sentiment_label": "neutral"})
    assert read_more_allowed_for_sentiment(row, show_sentiment=False) is True


def test_read_more_positive_negative_only_when_sentiment_shown() -> None:
    assert read_more_allowed_for_sentiment(pd.Series({"sentiment_label": "positive"}), show_sentiment=True)
    assert read_more_allowed_for_sentiment(pd.Series({"sentiment_label": "Negative"}), show_sentiment=True)
    assert not read_more_allowed_for_sentiment(pd.Series({"sentiment_label": "neutral"}), show_sentiment=True)
    assert not read_more_allowed_for_sentiment(pd.Series({"sentiment_label": "NEUTRAL"}), show_sentiment=True)


def test_read_more_unlabeled_or_missing_column_when_sentiment_shown() -> None:
    row = pd.Series({"sentiment_label": float("nan")})
    assert not read_more_allowed_for_sentiment(row, show_sentiment=True)
    assert not read_more_allowed_for_sentiment(pd.Series({}), show_sentiment=True)
