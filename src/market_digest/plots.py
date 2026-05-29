"""Matplotlib helpers for corpus analytics (Phase 4)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from matplotlib.figure import Figure


def daily_article_counts(df: pd.DataFrame) -> pd.Series:
    """Count articles per UTC calendar day (``published_at`` floor)."""
    if df.empty or "published_at" not in df.columns:
        return pd.Series(dtype="int64")
    days = pd.to_datetime(df["published_at"], utc=True).dt.floor("D")
    return days.value_counts().sort_index()


def publication_frequency_figure(
    market_df: pd.DataFrame,
    company_df: pd.DataFrame,
    *,
    title: str = "Articles per day (UTC)",
) -> "Figure":
    """Line chart: market vs company daily counts (aligned index)."""
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    m = daily_article_counts(market_df).rename("market_news")
    c = daily_article_counts(company_df).rename("company_news")
    combined = pd.concat([m, c], axis=1).fillna(0).astype(int)
    if combined.empty:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.text(0.5, 0.5, "No articles in cache", ha="center", va="center")
        ax.set_axis_off()
        fig.suptitle(title)
        fig.tight_layout()
        return fig

    fig, ax = plt.subplots(figsize=(10, 4))
    combined.index = pd.to_datetime(combined.index)
    for col in combined.columns:
        ax.plot(combined.index, combined[col], marker="o", linewidth=1.5, label=col)
    ax.set_title(title)
    ax.set_ylabel("Count")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig
