from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from market_digest.exploration import build_exploration_frame, explore_dependencies_message


def test_build_exploration_frame_both() -> None:
    ts = datetime(2026, 5, 10, 12, 0, tzinfo=timezone.utc)
    m = pd.DataFrame(
        {
            "title": ["A"],
            "summary": ["s"],
            "published_at": pd.to_datetime([ts], utc=True),
        }
    )
    c = pd.DataFrame(
        {
            "title": ["B"],
            "summary": ["t"],
            "published_at": pd.to_datetime([ts], utc=True),
        }
    )
    out = build_exploration_frame(m, c, "both")
    assert len(out) == 2
    assert set(out["_corpus_slice"]) == {"market_news", "company_news"}
    assert "_text" in out.columns


def test_explore_dependencies_returns_none_or_string() -> None:
    msg = explore_dependencies_message()
    assert msg is None or "pip install" in msg
