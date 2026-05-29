"""Per-ticker sentiment rollups for watchlist UI (positive vs negative mix)."""

from __future__ import annotations

from typing import Any

import pandas as pd


def watchlist_tone_summary(df: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """One row per ticker with counts and ``pos_share = positive / (positive + negative)``.

    Neutral and unlabeled rows are excluded from ``pos_share`` (denominator is only
    articles labeled positive or negative). ``pos_share`` is ``NaN`` when that
    denominator is zero.
    """
    if not tickers:
        return pd.DataFrame()
    if df.empty or "symbol_requested" not in df.columns:
        return pd.DataFrame(
            {
                "ticker": tickers,
                "articles": [0] * len(tickers),
                "positive": [0] * len(tickers),
                "negative": [0] * len(tickers),
                "neutral": [0] * len(tickers),
                "unlabeled": [0] * len(tickers),
                "pos_share": [float("nan")] * len(tickers),
            }
        )

    sym_col = df["symbol_requested"].astype(str).str.upper()
    has_label_col = "sentiment_label" in df.columns

    rows: list[dict[str, Any]] = []
    for tk in tickers:
        tk_u = str(tk).strip().upper()
        sub = df.loc[sym_col == tk_u]
        n = int(len(sub))
        pos = neg = neu = 0
        unlabeled = n
        pos_share = float("nan")

        if has_label_col and n > 0:
            lab = sub["sentiment_label"]
            mask = lab.notna()
            unlabeled = int((~mask).sum())
            lc = lab[mask].astype(str).str.lower()
            pos = int((lc == "positive").sum())
            neg = int((lc == "negative").sum())
            neu = int((lc == "neutral").sum())
            denom = pos + neg
            if denom > 0:
                pos_share = pos / denom

        rows.append(
            {
                "ticker": tk_u,
                "articles": n,
                "positive": pos,
                "negative": neg,
                "neutral": neu,
                "unlabeled": unlabeled,
                "pos_share": pos_share,
            }
        )

    return pd.DataFrame(rows)
