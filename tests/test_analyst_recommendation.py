from __future__ import annotations

import httpx
import pandas as pd

from market_digest.analyst_recommendation import (
    attach_analyst_consensus_to_tone_df,
    consensus_bhs_from_row,
    pick_latest_recommendation_row,
    recommendation_cache_stats,
    recommendation_db_path,
    _get_cached,
    _put_cached,
)
from market_digest.config import Settings
from market_digest.finnhub import FinnhubClient


def test_pick_latest_sorts_by_period() -> None:
    rows = [
        {"period": "2020-01-01", "strongBuy": 0, "buy": 1, "hold": 9, "sell": 0, "strongSell": 0},
        {"period": "2024-06-01", "strongBuy": 5, "buy": 5, "hold": 2, "sell": 0, "strongSell": 0},
    ]
    latest = pick_latest_recommendation_row(rows)
    assert latest is not None
    assert latest["period"] == "2024-06-01"


def test_consensus_bhs_buy_strong() -> None:
    row = {"period": "2024-01-01", "strongBuy": 10, "buy": 5, "hold": 2, "sell": 0, "strongSell": 0}
    lab, det = consensus_bhs_from_row(row)
    assert lab == "BUY"
    assert "2024-01-01" in det


def test_consensus_bhs_hold_near_balance() -> None:
    row = {"period": "2024-01-01", "strongBuy": 2, "buy": 2, "hold": 6, "sell": 2, "strongSell": 2}
    lab, _ = consensus_bhs_from_row(row)
    assert lab == "HOLD"


def test_consensus_bhs_sell_side() -> None:
    row = {"period": "2024-01-01", "strongBuy": 0, "buy": 0, "hold": 2, "sell": 4, "strongSell": 6}
    lab, _ = consensus_bhs_from_row(row)
    assert lab == "SELL"


def test_consensus_empty_counts() -> None:
    row = {"period": "2024-01-01", "strongBuy": 0, "buy": 0, "hold": 0, "sell": 0, "strongSell": 0}
    lab, _ = consensus_bhs_from_row(row)
    assert lab == "—"


def test_recommendation_cache_roundtrip(tmp_path) -> None:
    s = Settings(finnhub_api_key="x", cache_dir=tmp_path)
    db = recommendation_db_path(s)
    assert recommendation_cache_stats(db)["rows"] == 0
    _put_cached(db, symbol="XOM", consensus="BUY", detail="test", payload_json="[]")
    assert _get_cached(db, "xom") == ("BUY", "test")
    assert recommendation_cache_stats(db)["rows"] == 1


def test_attach_no_key_sets_placeholder(tmp_path) -> None:
    s = Settings(finnhub_api_key=None, cache_dir=tmp_path)
    tone = pd.DataFrame(
        [
            {
                "ticker": "AAPL",
                "articles": 1,
                "positive": 0,
                "negative": 0,
                "neutral": 0,
                "unlabeled": 1,
                "pos_share": float("nan"),
            }
        ]
    )
    out = attach_analyst_consensus_to_tone_df(tone, s, refresh=False)
    assert out.iloc[0]["analyst_consensus"] == "—"
    assert "FINNHUB_API_KEY" in out.iloc[0]["analyst_detail"]


def test_attach_with_injected_client_and_cache(tmp_path) -> None:
    s = Settings(finnhub_api_key="k", cache_dir=tmp_path, finnhub_request_delay_sec=0.0)
    payload = [
        {"period": "2024-03-01", "strongBuy": 5, "buy": 5, "hold": 1, "sell": 0, "strongSell": 0},
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        assert "/stock/recommendation" in str(request.url)
        assert "symbol=CEG" in str(request.url)
        return httpx.Response(200, json=payload)

    transport = httpx.MockTransport(handler)
    http = httpx.Client(transport=transport)
    client = FinnhubClient(s, client=http, client_owned=False)
    tone = pd.DataFrame(
        [
            {
                "ticker": "CEG",
                "articles": 0,
                "positive": 0,
                "negative": 0,
                "neutral": 0,
                "unlabeled": 0,
                "pos_share": float("nan"),
            }
        ]
    )
    out = attach_analyst_consensus_to_tone_df(tone, s, refresh=False, finnhub_client=client)
    assert out.iloc[0]["analyst_consensus"] == "BUY"

    out2 = attach_analyst_consensus_to_tone_df(tone, s, refresh=False, finnhub_client=client)
    assert out2.iloc[0]["analyst_consensus"] == "BUY"
    http.close()


def test_recommendation_trends_http(tmp_path) -> None:
    payload = [{"period": "2024-01-01", "strongBuy": 1, "buy": 0, "hold": 0, "sell": 0, "strongSell": 0}]

    def handler(request: httpx.Request) -> httpx.Response:
        assert "/stock/recommendation" in str(request.url)
        assert "symbol=TSLA" in str(request.url)
        return httpx.Response(200, json=payload)

    transport = httpx.MockTransport(handler)
    s = Settings(finnhub_api_key="tok", finnhub_base_url="https://finnhub.io/api/v1", cache_dir=tmp_path)
    with httpx.Client(transport=transport) as http:
        client = FinnhubClient(s, client=http, client_owned=False)
        rows = client.recommendation_trends("tsla")
    assert rows == payload
