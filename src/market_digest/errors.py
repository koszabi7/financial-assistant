"""User-facing error formatting (Phase 8) — Finnhub HTTP, Ollama connectivity, and helpers."""

from __future__ import annotations

import json
from typing import Any

import httpx


class FinnhubRequestError(RuntimeError):
    """Finnhub REST call failed after a response or an unrecoverable transport error."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _snip_json(text: str, limit: int = 240) -> str:
    t = text.strip().replace("\n", " ")
    return t if len(t) <= limit else t[: limit - 3] + "..."


def finnhub_message_for_status(status_code: int, body: str) -> str:
    """Map Finnhub HTTP status to a short, actionable sentence."""
    snippet = _snip_json(body) if body else ""
    if status_code == 401:
        return (
            "Finnhub returned **401 Unauthorized** — check **FINNHUB_API_KEY** in `.env` "
            "(copy from https://finnhub.io/dashboard after signing in)."
        )
    if status_code == 403:
        return (
            "Finnhub returned **403 Forbidden** — the key may lack permission for this endpoint "
            "or the account may be restricted."
        )
    if status_code == 429:
        return (
            "Finnhub returned **429 Too Many Requests** (rate limit). "
            "Wait a minute, increase **FINNHUB_REQUEST_DELAY_SEC** in `.env`, or reduce watchlist size."
        )
    if 500 <= status_code <= 599:
        return (
            f"Finnhub returned **{status_code}** (server error). Retry later. "
            f"Response: {snippet or '(empty body)'}"
        )
    extra = f" Body: {snippet}" if snippet else ""
    return f"Finnhub HTTP **{status_code}**.{extra}"


def format_finnhub_error(exc: BaseException) -> str:
    """Turn an exception from ``FinnhubClient`` into UI/log text."""
    if isinstance(exc, FinnhubRequestError):
        return str(exc)
    if isinstance(exc, httpx.HTTPStatusError):
        sc = exc.response.status_code
        try:
            body = exc.response.text or ""
        except Exception:  # noqa: BLE001
            body = ""
        return finnhub_message_for_status(sc, body)
    if isinstance(exc, httpx.TimeoutException):
        return (
            "Finnhub request **timed out** — check your network, or try again "
            "(Finnhub may be slow under load)."
        )
    if isinstance(exc, httpx.RequestError):
        return (
            f"Could not reach Finnhub (**{exc.__class__.__name__}**): {exc}. "
            "Check **FINNHUB_BASE_URL** and your internet connection."
        )
    return str(exc)


def format_ollama_client_error(exc: BaseException) -> str:
    """Short hint for digest / sentiment when Ollama or the model call fails."""
    if isinstance(exc, httpx.HTTPStatusError):
        sc = exc.response.status_code
        if sc == 404:
            return (
                "Ollama HTTP **404** — the requested **model name** may not be pulled yet. "
                "Run `ollama pull <model>` for **OLLAMA_MODEL_DIGEST** / **OLLAMA_MODEL_CLASSIFICATION**."
            )
        try:
            detail = (exc.response.text or "").strip()[:200]
        except Exception:  # noqa: BLE001
            detail = ""
        tail = f" Details: {detail}" if detail else ""
        return f"Ollama HTTP **{sc}**.{tail}"

    if isinstance(exc, (httpx.ConnectError, ConnectionRefusedError, BrokenPipeError)):
        return (
            "Cannot connect to **Ollama** — start it (`ollama serve`) and confirm "
            "**OLLAMA_BASE_URL** (default `http://127.0.0.1:11434`) matches your setup."
        )

    if isinstance(exc, (httpx.TimeoutException, TimeoutError)):
        return "Ollama request **timed out** — the model may be loading; try again in a moment."

    msg = str(exc).strip()
    low = msg.lower()
    if "model" in low and ("not found" in low or "does not exist" in low or "pull" in low):
        return (
            f"{msg}\n\nIf the model is missing, run: `ollama pull <your-model>` "
            "for the digest / classification model in `.env`."
        )
    if len(msg) > 600:
        msg = msg[:597] + "..."
    return msg or f"{exc.__class__.__name__} (no message)"


def parse_finnhub_error_payload(text: str) -> dict[str, Any] | None:
    """Best-effort JSON body parse for tests and logging."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None
