"""Headless Finnhub fetch into local Parquet cache (Phase 8 CLI)."""

from __future__ import annotations

import argparse
import logging
import sys

from market_digest.config import load_settings
from market_digest.errors import FinnhubRequestError, format_finnhub_error
from market_digest.ingest import ingest_and_cache
from market_digest.watchlist_store import load_watchlist, merge_symbol_lists, symbols_for_ingest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fetch Finnhub market + company news into the local Parquet cache.",
    )
    parser.add_argument(
        "--extra-symbols",
        default="",
        help="Comma-separated tickers merged with the saved watchlist for this run only.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    settings = load_settings()
    if not settings.finnhub_api_key:
        logging.error("FINNHUB_API_KEY is not set. Copy .env.example to .env and add your key.")
        return 2

    saved = symbols_for_ingest(load_watchlist(settings.watchlist_path))
    extra = [
        s.strip().upper()
        for s in args.extra_symbols.replace(";", ",").split(",")
        if s.strip()
    ]
    ingest_syms = merge_symbol_lists(saved, extra)

    try:
        result = ingest_and_cache(settings, watchlist_symbols=ingest_syms)
    except FinnhubRequestError as exc:
        logging.error("%s", format_finnhub_error(exc))
        return 1
    except Exception as exc:  # noqa: BLE001
        logging.exception("Ingest failed: %s", exc)
        return 1

    m = result.manifest
    logging.info(
        "Wrote cache under %s — market=%s company=%s window=%s → %s",
        settings.cache_dir,
        m.market_row_count,
        m.company_row_count,
        m.window_start_date,
        m.window_end_date,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
