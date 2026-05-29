from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from io import BytesIO

import pandas as pd

from market_digest.plots import daily_article_counts, publication_frequency_figure


def test_daily_article_counts_groups_by_utc_day() -> None:
    df = pd.DataFrame(
        {
            "published_at": pd.to_datetime(
                [
                    "2026-05-10T10:00:00Z",
                    "2026-05-10T23:00:00Z",
                    "2026-05-11T01:00:00Z",
                ],
                utc=True,
            ),
        }
    )
    s = daily_article_counts(df)
    assert len(s) == 2
    assert s.sum() == 3


def test_publication_frequency_figure_smoke() -> None:
    m = pd.DataFrame(
        {
            "published_at": pd.to_datetime(["2026-05-10T12:00:00Z"], utc=True),
            "title": ["a"],
            "summary": ["s"],
            "url": ["https://a"],
            "source": ["Yahoo"],
        }
    )
    c = pd.DataFrame(
        {
            "published_at": pd.to_datetime(["2026-05-11T12:00:00Z"], utc=True),
            "title": ["b"],
            "summary": ["t"],
            "url": ["https://b"],
            "source": ["Yahoo"],
        }
    )
    fig = publication_frequency_figure(m, c)
    assert fig is not None
    buf = BytesIO()
    fig.savefig(buf, format="png")
    assert buf.tell() > 0
