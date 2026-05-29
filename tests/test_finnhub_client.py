from __future__ import annotations

import httpx
import pytest

from market_digest.config import Settings
from market_digest.errors import FinnhubRequestError
from market_digest.finnhub import FinnhubClient, finnhub_http_verify, parse_news_json


def test_finnhub_http_verify_defaults_to_certifi() -> None:
    s = Settings(finnhub_api_key="x")
    v = finnhub_http_verify(s)
    assert isinstance(v, str)
    assert v.endswith("cacert.pem")


def test_finnhub_http_verify_insecure() -> None:
    s = Settings(finnhub_api_key="x", finnhub_insecure_tls=True)
    assert finnhub_http_verify(s) is False


def test_finnhub_http_verify_custom_ca(tmp_path) -> None:
    pem = tmp_path / "ca.pem"
    pem.write_text("dummy", encoding="utf-8")
    s = Settings(finnhub_api_key="x", finnhub_ca_bundle=pem)
    assert finnhub_http_verify(s) == str(pem)


def test_finnhub_client_requires_api_key() -> None:
    settings = Settings(finnhub_api_key=None)
    client = FinnhubClient(settings)
    with pytest.raises(ValueError, match="FINNHUB_API_KEY"):
        client.market_news()


def test_market_news_parses_json_array() -> None:
    payload = [
        {
            "category": "technology",
            "datetime": 1596589501,
            "headline": "Test headline",
            "id": 5085164,
            "image": None,
            "related": "AAPL",
            "source": "Yahoo",
            "summary": "Summary text.",
            "url": "https://example.com/a",
        }
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("x-finnhub-token") == "test-token"
        assert "/news" in str(request.url)
        assert "category=general" in str(request.url)
        return httpx.Response(200, json=payload)

    transport = httpx.MockTransport(handler)
    settings = Settings(finnhub_api_key="test-token", finnhub_base_url="https://finnhub.io/api/v1")
    with httpx.Client(transport=transport) as http:
        client = FinnhubClient(settings, client=http, client_owned=False)
        out = client.market_news("general")
    assert out == payload


def test_company_news_query_params() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("x-finnhub-token") == "secret"
        u = str(request.url)
        assert "symbol=AAPL" in u
        assert "from=2026-05-07" in u
        assert "to=2026-05-14" in u
        return httpx.Response(200, json=[])

    transport = httpx.MockTransport(handler)
    settings = Settings(finnhub_api_key="secret")
    with httpx.Client(transport=transport) as http:
        client = FinnhubClient(settings, client=http, client_owned=False)
        client.company_news("aapl", date_from="2026-05-07", date_to="2026-05-14")


def test_market_news_401_raises_finnhub_request_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "Invalid API key"})

    transport = httpx.MockTransport(handler)
    settings = Settings(finnhub_api_key="bad")
    with httpx.Client(transport=transport) as http:
        client = FinnhubClient(settings, client=http, client_owned=False)
        with pytest.raises(FinnhubRequestError) as ei:
            client.market_news("general")
    assert ei.value.status_code == 401
    assert "401" in str(ei.value) or "API key" in str(ei.value)


def test_parse_news_json_accepts_fixture_array() -> None:
    text = """[{"id":1,"datetime":100,"headline":"H","summary":"S","url":"https://x","source":"Y"}]"""
    rows = parse_news_json(text)
    assert len(rows) == 1
    assert rows[0]["id"] == 1


def test_parse_news_json_rejects_non_array() -> None:
    with pytest.raises(ValueError, match="array"):
        parse_news_json('{"items":[]}')


def test_parse_news_json_invalid_syntax() -> None:
    with pytest.raises(ValueError, match="Invalid JSON"):
        parse_news_json("not json")
