"""Optional Selenium + trafilatura fetch for article body text."""

from __future__ import annotations

import hashlib
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from market_digest.config import Settings
from market_digest.preprocess import collapse_whitespace

_LOGGER = logging.getLogger(__name__)


def full_article_dependencies_message() -> str | None:
    """Return install hint if optional deps are missing, else ``None``."""
    try:
        import selenium  # noqa: F401
        import trafilatura  # noqa: F401
    except ImportError:
        return 'Full-article mode needs: pip install -e ".[full_article]" (Selenium + Chrome + trafilatura).'
    return None


def fulltext_cache_path(settings: Settings) -> Path:
    return Path(settings.cache_dir) / "article_fulltext.sqlite"


def _init_ft_db(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS article_fulltext (
            url_hash TEXT NOT NULL PRIMARY KEY,
            url TEXT NOT NULL,
            body_text TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.commit()


def get_cached_fulltext(path: Path, *, url: str) -> str | None:
    h = hashlib.sha256(url.strip().encode("utf-8")).hexdigest()
    if not path.is_file():
        return None
    conn = sqlite3.connect(path)
    try:
        _init_ft_db(conn)
        cur = conn.execute("SELECT body_text FROM article_fulltext WHERE url_hash = ?", (h,))
        row = cur.fetchone()
        if row is None:
            return None
        return str(row[0]) if row[0] else None
    finally:
        conn.close()


def put_cached_fulltext(path: Path, *, url: str, body_text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256(url.strip().encode("utf-8")).hexdigest()
    conn = sqlite3.connect(path)
    try:
        _init_ft_db(conn)
        ts = datetime.now(timezone.utc).isoformat()
        conn.execute(
            """
            INSERT INTO article_fulltext (url_hash, url, body_text, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(url_hash) DO UPDATE SET
                body_text = excluded.body_text,
                updated_at = excluded.updated_at,
                url = excluded.url
            """,
            (h, url[:2048], body_text, ts),
        )
        conn.commit()
    finally:
        conn.close()


def _fetch_html_with_selenium(url: str, settings: Settings) -> str:
    from selenium import webdriver
    from selenium.webdriver.chrome.options import Options
    from selenium.webdriver.chrome.service import Service

    opts = Options()
    if settings.selenium_headless:
        opts.add_argument("--headless=new")
    opts.add_argument("--disable-gpu")
    opts.add_argument("--no-sandbox")
    opts.add_argument("--disable-dev-shm-usage")
    opts.add_argument("--window-size=1280,2000")
    opts.add_argument(
        "--user-agent=Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    )
    try:
        from webdriver_manager.chrome import ChromeDriverManager

        service = Service(ChromeDriverManager().install())
    except ImportError:
        service = Service()
    driver = webdriver.Chrome(service=service, options=opts)
    try:
        driver.set_page_load_timeout(float(settings.selenium_page_load_timeout_sec))
        driver.get(url)
        return driver.page_source or ""
    finally:
        driver.quit()


def fetch_article_plain_text(url: str, settings: Settings) -> str:
    """Return extracted plain text, or empty string on failure. Uses SQLite cache by URL."""
    raw_u = str(url or "").strip()
    if not raw_u.startswith(("http://", "https://")):
        return ""
    if full_article_dependencies_message() is not None:
        return ""

    cpath = fulltext_cache_path(settings)
    cached = get_cached_fulltext(cpath, url=raw_u)
    if cached is not None and cached.strip():
        return cached.strip()[: int(settings.full_article_max_chars)]

    try:
        html = _fetch_html_with_selenium(raw_u, settings)
    except Exception as exc:  # noqa: BLE001
        _LOGGER.warning("Selenium fetch failed url=%s: %s", raw_u[:120], exc, exc_info=True)
        return ""

    try:
        import trafilatura

        extracted = trafilatura.extract(
            html,
            include_comments=False,
            include_tables=False,
            favor_recall=True,
        )
    except Exception as exc:  # noqa: BLE001
        _LOGGER.warning("trafilatura extract failed url=%s: %s", raw_u[:120], exc, exc_info=True)
        extracted = None

    text = collapse_whitespace(str(extracted or ""))
    if len(text) < 80:
        _LOGGER.info("Extracted text very short (%s chars) for %s", len(text), raw_u[:120])
    cap = int(settings.full_article_max_chars)
    text = text[:cap].strip()
    if text:
        put_cached_fulltext(cpath, url=raw_u, body_text=text)
    return text
