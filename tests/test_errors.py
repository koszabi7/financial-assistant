from __future__ import annotations

import httpx

from market_digest.errors import (
    FinnhubRequestError,
    format_finnhub_error,
    format_ollama_client_error,
    parse_finnhub_error_payload,
)


def test_format_ollama_connect_error() -> None:
    msg = format_ollama_client_error(httpx.ConnectError("Connection refused"))
    assert "Ollama" in msg or "connect" in msg.lower()


def test_format_ollama_404_model() -> None:
    req = httpx.Request("GET", "http://127.0.0.1:11434/api/chat")
    resp = httpx.Response(404, request=req, text="not found")
    err = httpx.HTTPStatusError("nope", request=req, response=resp)
    msg = format_ollama_client_error(err)
    assert "404" in msg
    assert "pull" in msg.lower() or "model" in msg.lower()


def test_format_finnhub_wraps_finnhub_request_error() -> None:
    e = FinnhubRequestError("custom", status_code=418)
    assert format_finnhub_error(e) == "custom"


def test_parse_finnhub_error_payload_dict() -> None:
    assert parse_finnhub_error_payload('{"error":"x"}') == {"error": "x"}


def test_parse_finnhub_error_payload_non_dict() -> None:
    assert parse_finnhub_error_payload("[]") is None
