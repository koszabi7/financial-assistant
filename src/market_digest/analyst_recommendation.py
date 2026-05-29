"""Finnhub analyst recommendation trends → BUY / HOLD / SELL for watchlist UI."""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from market_digest.config import Settings
from market_digest.errors import FinnhubRequestError
from market_digest.finnhub import FinnhubClient
from market_digest.ingest import _sleep

_LOGGER = logging.getLogger(__name__)

RECOMMENDATION_CACHE_VERSION = "1"


def recommendation_db_path(settings: Settings) -> Path:
    return Path(settings.cache_dir) / "analyst_recommendation.sqlite"


def _init_db(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS analyst_recommendation (
            symbol TEXT NOT NULL PRIMARY KEY,
            consensus TEXT NOT NULL,
            detail TEXT NOT NULL,
            payload_json TEXT,
            cache_version TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.commit()


def _get_cached(path: Path, symbol: str) -> tuple[str, str] | None:
    sym = symbol.strip().upper()
    if not path.is_file():
        return None
    conn = sqlite3.connect(path)
    try:
        _init_db(conn)
        cur = conn.execute(
            """
            SELECT consensus, detail FROM analyst_recommendation
            WHERE symbol = ? AND cache_version = ?
            """,
            (sym, RECOMMENDATION_CACHE_VERSION),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return str(row[0]), str(row[1])
    finally:
        conn.close()


def _put_cached(
    path: Path,
    *,
    symbol: str,
    consensus: str,
    detail: str,
    payload_json: str | None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sym = symbol.strip().upper()
    conn = sqlite3.connect(path)
    try:
        _init_db(conn)
        ts = datetime.now(timezone.utc).isoformat()
        conn.execute(
            """
            INSERT INTO analyst_recommendation
            (symbol, consensus, detail, payload_json, cache_version, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(symbol) DO UPDATE SET
                consensus = excluded.consensus,
                detail = excluded.detail,
                payload_json = excluded.payload_json,
                cache_version = excluded.cache_version,
                updated_at = excluded.updated_at
            """,
            (sym, consensus, detail, payload_json, RECOMMENDATION_CACHE_VERSION, ts),
        )
        conn.commit()
    finally:
        conn.close()


def _as_int(v: Any) -> int:
    if v is None:
        return 0
    try:
        if isinstance(v, bool):
            return int(v)
        return int(float(v))
    except (TypeError, ValueError):
        return 0


def pick_latest_recommendation_row(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Return the newest period row (Finnhub uses ``period`` like ``2024-01-01``)."""
    if not rows:
        return None
    valid: list[tuple[str, dict[str, Any]]] = []
    for r in rows:
        if not isinstance(r, dict):
            continue
        p = r.get("period")
        if p is None:
            valid.append(("", r))
        else:
            valid.append((str(p).strip(), r))
    if not valid:
        return None
    valid.sort(key=lambda x: x[0], reverse=True)
    return valid[0][1]


def consensus_bhs_from_row(row: dict[str, Any]) -> tuple[str, str]:
    """Map one Finnhub period row to ``BUY`` / ``HOLD`` / ``SELL`` or ``—``.

    Uses net buy-side minus sell-side vs 20% of total analyst opinions (minimum slack 1).
    """
    sb = _as_int(row.get("strongBuy"))
    b = _as_int(row.get("buy"))
    h = _as_int(row.get("hold"))
    s = _as_int(row.get("sell"))
    ss = _as_int(row.get("strongSell"))
    total = sb + b + h + s + ss
    if total <= 0:
        return "—", "No analyst counts in latest period"
    buy_side = sb + b
    sell_side = s + ss
    net = buy_side - sell_side
    thresh = max(1.0, 0.2 * total)
    if net > thresh:
        label = "BUY"
    elif net < -thresh:
        label = "SELL"
    else:
        label = "HOLD"
    period = row.get("period", "?")
    detail = f"{period}: buy-side {buy_side}, hold {h}, sell-side {sell_side}"
    return label, detail


def fetch_consensus_for_symbol(
    settings: Settings,
    symbol: str,
    *,
    client: FinnhubClient | None = None,
) -> tuple[str, str]:
    """Fetch Finnhub recommendation trends and return ``(BUY|HOLD|SELL|—, detail)``."""
    if client is not None:
        rows = client.recommendation_trends(symbol)
    else:
        with FinnhubClient(settings) as c:
            rows = c.recommendation_trends(symbol)
    latest = pick_latest_recommendation_row(rows)
    if latest is None:
        return "—", "No recommendation data from Finnhub"
    return consensus_bhs_from_row(latest)


def attach_analyst_consensus_to_tone_df(
    tone_df: pd.DataFrame,
    settings: Settings,
    *,
    refresh: bool = False,
    finnhub_client: FinnhubClient | None = None,
) -> pd.DataFrame:
    """Add analyst_consensus and analyst_detail via SQLite cache and Finnhub."""
    if tone_df.empty or "ticker" not in tone_df.columns:
        return tone_df
    out = tone_df.copy()
    if not settings.finnhub_api_key:
        out["analyst_consensus"] = "—"
        out["analyst_detail"] = "Set FINNHUB_API_KEY to load analyst consensus"
        return out

    db = recommendation_db_path(settings)
    consensus_list: list[str] = []
    detail_list: list[str] = []

    own_client = finnhub_client is None
    cm: FinnhubClient | None = None
    client = finnhub_client
    if own_client:
        cm = FinnhubClient(settings)
        client = cm.__enter__()
    assert client is not None
    try:
        for i, tk in enumerate(out["ticker"].astype(str).str.strip().str.upper()):
            if i > 0:
                _sleep(settings)
            sym = str(tk).strip().upper()
            if not sym:
                consensus_list.append("—")
                detail_list.append("")
                continue
            if not refresh:
                hit = _get_cached(db, sym)
                if hit is not None:
                    consensus_list.append(hit[0])
                    detail_list.append(hit[1])
                    continue
            try:
                rows = client.recommendation_trends(sym)
                latest = pick_latest_recommendation_row(rows)
                if latest is None:
                    lab, det = "—", "No recommendation data from Finnhub"
                else:
                    lab, det = consensus_bhs_from_row(latest)
                payload = json.dumps(rows) if rows else None
            except FinnhubRequestError as exc:
                _LOGGER.warning("Finnhub recommendation for %s: %s", sym, exc)
                lab, det = "—", str(exc)[:200]
                payload = None
            except Exception as exc:  # noqa: BLE001
                _LOGGER.warning("Recommendation fetch failed %s: %s", sym, exc, exc_info=True)
                lab, det = "—", f"Error: {exc.__class__.__name__}"
                payload = None
            _put_cached(db, symbol=sym, consensus=lab, detail=det, payload_json=payload)
            consensus_list.append(lab)
            detail_list.append(det)
    finally:
        if own_client and cm is not None:
            cm.close()

    out["analyst_consensus"] = consensus_list
    out["analyst_detail"] = detail_list
    return out


def recommendation_cache_stats(path: Path) -> dict[str, int]:
    if not path.is_file():
        return {"rows": 0}
    conn = sqlite3.connect(path)
    try:
        _init_db(conn)
        n = conn.execute("SELECT COUNT(*) FROM analyst_recommendation").fetchone()[0]
        return {"rows": int(n)}
    finally:
        conn.close()


UI_ANALYST_CONSENSUS_DISCLAIMER = (
    "**Analyst view** is derived from Finnhub **recommendation trend counts** (latest period); "
    "it is **not** trading advice and may disagree with your own view or news tone."
)
