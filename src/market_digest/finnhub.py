from __future__ import annotations

import json
import logging
from typing import Any, Literal

import certifi
import httpx

from market_digest.config import Settings
from market_digest.errors import FinnhubRequestError, finnhub_message_for_status

_LOGGER = logging.getLogger(__name__)

MarketNewsCategory = Literal["general", "forex", "crypto", "merger"]


def finnhub_http_verify(settings: Settings) -> bool | str:
    """Trust store for ``httpx`` TLS verification (Finnhub HTTPS).

    Defaults to **certifi**'s CA bundle, which fixes many macOS
    ``CERTIFICATE_VERIFY_FAILED`` setups where the interpreter has no usable
    system store. Override with ``FINNHUB_CA_BUNDLE`` or (last resort)
    ``FINNHUB_INSECURE_TLS=true``.
    """
    if settings.finnhub_insecure_tls:
        return False
    if settings.finnhub_ca_bundle is not None:
        return str(settings.finnhub_ca_bundle)
    return certifi.where()


class FinnhubClient:
    """Thin Finnhub REST client. Auth: `X-Finnhub-Token` header."""

    def __init__(
        self,
        settings: Settings,
        *,
        client: httpx.Client | None = None,
        client_owned: bool = False,
    ) -> None:
        self._settings = settings
        self._client = client
        self._client_owned = client_owned

    def __enter__(self) -> FinnhubClient:
        if self._client is None:
            self._client = httpx.Client(
                timeout=30.0,
                verify=finnhub_http_verify(self._settings),
            )
            self._client_owned = True
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def close(self) -> None:
        if self._client is not None and self._client_owned:
            self._client.close()
            self._client = None
            self._client_owned = False

    def _require_key(self) -> str:
        key = self._settings.finnhub_api_key
        if not key:
            raise ValueError(
                "FINNHUB_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        return key

    def _request(self, path: str, params: dict[str, Any]) -> Any:
        key = self._require_key()
        base = self._settings.finnhub_base_url_normalized()
        url = f"{base}{path}"
        client = self._client or httpx.Client(
            timeout=30.0,
            verify=finnhub_http_verify(self._settings),
        )
        owned = self._client is None
        try:
            resp = client.get(
                url,
                params=params,
                headers={"X-Finnhub-Token": key},
            )
            try:
                resp.raise_for_status()
            except httpx.HTTPStatusError as exc:
                body = ""
                try:
                    body = exc.response.text or ""
                except Exception:  # noqa: BLE001
                    pass
                msg = finnhub_message_for_status(exc.response.status_code, body)
                _LOGGER.warning(
                    "Finnhub %s %s -> HTTP %s",
                    path,
                    url,
                    exc.response.status_code,
                )
                raise FinnhubRequestError(msg, status_code=exc.response.status_code) from exc
            try:
                return resp.json()
            except json.JSONDecodeError as exc:
                _LOGGER.error(
                    "Finnhub invalid JSON from %s (HTTP %s)",
                    url,
                    resp.status_code,
                )
                raise FinnhubRequestError(
                    "Finnhub returned a response that is not valid JSON. "
                    "Check FINNHUB_BASE_URL and that you are calling the real Finnhub API."
                ) from exc
        except httpx.RequestError as exc:
            _LOGGER.error("Finnhub transport error for %s: %s", url, exc)
            raise FinnhubRequestError(
                f"Could not reach Finnhub ({exc.__class__.__name__}): {exc}. "
                "Check FINNHUB_BASE_URL and your network."
            ) from exc
        finally:
            if owned:
                client.close()

    def market_news(self, category: MarketNewsCategory = "general") -> list[dict[str, Any]]:
        """GET /news — not date-filtered by Finnhub; filter client-side after fetch."""
        data = self._request("/news", {"category": category})
        if not isinstance(data, list):
            raise ValueError(f"Unexpected /news response: {type(data).__name__}")
        return data

    def company_news(
        self,
        symbol: str,
        *,
        date_from: str,
        date_to: str,
    ) -> list[dict[str, Any]]:
        """GET /company-news — `date_from` / `date_to` as YYYY-MM-DD."""
        sym = symbol.strip().upper()
        if not sym:
            raise ValueError("symbol must be non-empty")
        data = self._request(
            "/company-news",
            {"symbol": sym, "from": date_from, "to": date_to},
        )
        if not isinstance(data, list):
            raise ValueError(f"Unexpected /company-news response: {type(data).__name__}")
        return data

    def recommendation_trends(self, symbol: str) -> list[dict[str, Any]]:
        """GET /stock/recommendation — analyst count breakdown per reporting period."""
        sym = symbol.strip().upper()
        if not sym:
            raise ValueError("symbol must be non-empty")
        data = self._request("/stock/recommendation", {"symbol": sym})
        if not isinstance(data, list):
            raise ValueError(f"Unexpected /stock/recommendation response: {type(data).__name__}")
        return data


def parse_news_json(text: str) -> list[dict[str, Any]]:
    """Parse a JSON array of articles (fixtures / tests)."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON: {exc}") from exc
    if not isinstance(data, list):
        raise ValueError("Top-level JSON must be an array")
    return data
