"""Streamlit entrypoint — sidebar Home / Ingestion + news feeds, digest, exploration."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
_APP = _ROOT / "app"
for _p in (_SRC, _APP):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import pandas as pd
import streamlit as st

from market_digest import __version__
from market_digest.cache import read_cache
from market_digest.config import load_settings
from market_digest.digest import UI_DIGEST_DISCLAIMER, generate_weekly_market_digest
from market_digest.article_card_summary import (
    CARD_FULL_ARTICLE_PROMPT_VERSION,
    CARD_SUMMARY_PROMPT_VERSION,
    UI_CARD_FULL_ARTICLE_DISCLAIMER,
    UI_CARD_SUMMARY_DISCLAIMER,
    card_summary_cache_stats,
    card_summary_db_path,
    count_nonempty_card_shorts,
    count_rows_eligible_for_polar_card_summary,
    enrich_dataframe_with_card_summaries,
)
from market_digest.full_article_fetch import full_article_dependencies_message
from market_digest.errors import format_finnhub_error, format_ollama_client_error
from market_digest.exploration import (
    CorpusChoice,
    explore_dependencies_message,
    exploration_scatter_figure,
    run_exploration,
)
from market_digest.ingest import ingest_and_cache
from market_digest.plots import publication_frequency_figure
from market_digest.preprocess import reapply_preprocess_from_cache
from market_digest.sentiment import (
    SENTIMENT_PROMPT_VERSION,
    UI_SENTIMENT_DISCLAIMER,
    enrich_watchlist_dataframe_with_sentiment,
    sentiment_cache_stats,
    sentiment_db_path,
)
from market_digest.watchlist_store import (
    WatchlistEntry,
    filter_company_news_for_watchlist,
    filter_dataframe_by_sentiment_labels,
    load_watchlist,
    merge_symbol_lists,
    save_watchlist,
    symbols_for_ingest,
)
from market_digest.watchlist_tone import watchlist_tone_summary
from market_digest.analyst_recommendation import (
    UI_ANALYST_CONSENSUS_DISCLAIMER,
    attach_analyst_consensus_to_tone_df,
    recommendation_cache_stats,
    recommendation_db_path,
)

from ui_news_feed import render_digest_card_feed, render_news_feed


def _style_watchlist_analyst_column(series: pd.Series) -> list[str]:
    out: list[str] = []
    for v in series:
        t = str(v).strip().upper()
        if t == "BUY":
            out.append("background-color: #c5e1a5; color: #1b5e20; font-weight: 700;")
        elif t == "SELL":
            out.append("background-color: #ef9a9a; color: #b71c1c; font-weight: 700;")
        elif t == "HOLD":
            out.append("background-color: #ffe082; color: #e65100; font-weight: 700;")
        else:
            out.append("background-color: #eceff1; color: #546e7a; font-weight: 500;")
    return out


def _render_watchlist_tone_table(show_tbl: pd.DataFrame) -> None:
    num_cols = [c for c in ("Articles", "Positive", "Negative", "Neutral", "Unlabeled") if c in show_tbl.columns]
    styler = show_tbl.style
    if "Analyst view" in show_tbl.columns:
        styler = styler.apply(_style_watchlist_analyst_column, subset=["Analyst view"], axis=0)
    if num_cols:
        styler = styler.set_properties(
            subset=num_cols,
            **{"text-align": "right", "font-variant-numeric": "tabular-nums"},
        )
    if "Ticker" in show_tbl.columns:
        styler = styler.set_properties(subset=["Ticker"], **{"font-weight": "600"})
    if "Positive share (+/−)" in show_tbl.columns:
        styler = styler.set_properties(
            subset=["Positive share (+/−)"],
            **{"text-align": "center", "font-variant-numeric": "tabular-nums"},
        )
    h = min(140 + 42 * len(show_tbl), 420)
    st.dataframe(
        styler,
        use_container_width=True,
        hide_index=True,
        height=h,
        column_config={
            "Ticker": st.column_config.TextColumn("Ticker", width="small"),
            "Analyst view": st.column_config.TextColumn(
                "Analyst view",
                width="small",
                help="BUY / HOLD / SELL from latest Finnhub recommendation period (count-based; not investment advice).",
            ),
            "Articles": st.column_config.NumberColumn("Articles", format="%d", width="small"),
            "Positive": st.column_config.NumberColumn("Positive", format="%d", width="small"),
            "Negative": st.column_config.NumberColumn("Negative", format="%d", width="small"),
            "Neutral": st.column_config.NumberColumn("Neutral", format="%d", width="small"),
            "Unlabeled": st.column_config.NumberColumn("Unlabeled", format="%d", width="small"),
            "Positive share (+/−)": st.column_config.TextColumn(
                "News +/− share",
                width="small",
                help="Share of **positive** among articles labeled positive or negative only.",
            ),
        },
    )


def _enrich_card_summaries_with_progress(
    df: pd.DataFrame,
    settings,
    *,
    summarize_only_polar_sentiment: bool = False,
    use_full_article_for_polar: bool = False,
) -> pd.DataFrame:
    """Run card-summary enrichment and update a Streamlit progress bar (row-based)."""
    if df.empty:
        return enrich_dataframe_with_card_summaries(
            df,
            settings,
            summarize_only_polar_sentiment=summarize_only_polar_sentiment,
            use_full_article_for_polar=use_full_article_for_polar,
        )
    total = len(df)
    bar = st.progress(0, text=f"0% (0/{total})")

    def _on(done: int, t: int) -> None:
        if t <= 0:
            bar.progress(1.0, text="100%")
            return
        frac = min(1.0, max(0.0, done / t))
        pct = int(100 * frac)
        bar.progress(frac, text=f"{pct}% ({done}/{t})")

    out = enrich_dataframe_with_card_summaries(
        df,
        settings,
        on_progress=_on,
        summarize_only_polar_sentiment=summarize_only_polar_sentiment,
        use_full_article_for_polar=use_full_article_for_polar,
    )
    bar.progress(1.0, text=f"100% ({total}/{total})")
    return out


st.set_page_config(page_title="Market News Digest", layout="wide")
st.title("Market News Digest")
st.caption(
    f"v{__version__} — Phase 8: logging, clearer API/Ollama errors, tests, headless fetch CLI"
)

settings = load_settings()

with st.sidebar:
    st.markdown("### Views")
    page = st.radio(
        "Navigation",
        [
            "Home",
            "Ingestion",
            "Data & metadata",
            "Watchlist feed",
            "Publication frequency",
            "Corpus exploration",
            "Weekly digest",
        ],
        key="nav_main",
        label_visibility="collapsed",
    )
    st.divider()
    with st.expander("Environment & configuration", expanded=False):
        st.json(
            {
                "finnhub_base_url": settings.finnhub_base_url,
                "finnhub_api_key_set": bool(settings.finnhub_api_key),
                "finnhub_tls": (
                    "insecure (verify disabled)"
                    if settings.finnhub_insecure_tls
                    else (
                        f"custom CA: {settings.finnhub_ca_bundle}"
                        if settings.finnhub_ca_bundle
                        else "certifi CA bundle (default)"
                    )
                ),
                "cache_dir": str(settings.cache_dir),
                "watchlist_path": str(settings.watchlist_path),
                "finnhub_request_delay_sec": settings.finnhub_request_delay_sec,
                "hf_embedding_model": settings.hf_embedding_model,
                "embedding_dedupe_enabled": settings.embedding_dedupe_enabled,
                "embedding_dedupe_threshold": settings.embedding_dedupe_threshold,
                "ollama_base_url": settings.ollama_base_url,
                "ollama_model_digest": settings.ollama_model_digest,
                "ollama_model_classification": settings.ollama_model_classification,
                "ollama_sentiment_temperature": settings.ollama_sentiment_temperature,
                "ollama_card_summary_temperature": settings.ollama_card_summary_temperature,
                "ollama_card_summary_structured_method": settings.ollama_card_summary_structured_method,
                "ollama_digest_temperature": settings.ollama_digest_temperature,
                "digest_max_articles": settings.digest_max_articles,
                "digest_max_chars": settings.digest_max_chars,
            }
        )
    if settings.finnhub_insecure_tls:
        st.warning(
            "**FINNHUB_INSECURE_TLS** is enabled — TLS verification is off. "
            "Use only for local debugging."
        )
    if settings.hf_embedding_model and settings.embedding_dedupe_enabled:
        st.caption(
            "Embedding dedupe on — `pip install -e \".[embeddings]\"` if imports fail."
        )
    st.caption('Corpus map: `pip install -e ".[explore]"`')
    st.caption("Digest: LangChain + Ollama (`OLLAMA_*`).")

bundle = read_cache(settings.cache_dir)

if page == "Home":
    st.subheader("Welcome")
    st.markdown(
        "Use the sidebar to move between **Ingestion** (Finnhub fetch, watchlist), "
        "cached **news feeds**, charts, exploration, and the **weekly digest**."
    )
    if bundle is None:
        st.info(
            f"No snapshot on disk under `{settings.cache_dir}` yet. "
            "Open **Ingestion** in the sidebar to configure tickers and run **Fetch from Finnhub & write cache**."
        )
    else:
        m0 = bundle.manifest
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Market articles", m0.market_row_count)
        c2.metric("Company articles", m0.company_row_count)
        c3.metric("UTC window start", str(m0.window_start_date))
        c4.metric("UTC window end", str(m0.window_end_date))
        st.caption(
            f"Last fetch **{m0.fetched_at.isoformat()}** — categories: {', '.join(m0.market_categories)}. "
            f"Company-news symbols in that run: {', '.join(m0.watchlist_symbols) or '(none)'}"
        )

elif page == "Ingestion":
    st.subheader("Ingestion")
    st.markdown(
        "**Saved watchlist** (JSON) is merged with **optional one-off tickers** for each Finnhub fetch."
    )
    entries_disk = load_watchlist(settings.watchlist_path)
    if entries_disk:
        df_wl = pd.DataFrame([e.model_dump() for e in entries_disk])
    else:
        df_wl = pd.DataFrame(
            {
                "ticker": pd.Series(dtype="string"),
                "company_name": pd.Series(dtype="string"),
            }
        )
    df_wl["ticker"] = df_wl["ticker"].astype("string").fillna("")
    df_wl["company_name"] = df_wl["company_name"].astype("string")
    edited_wl = st.data_editor(
        df_wl,
        num_rows="dynamic",
        use_container_width=True,
        key="watchlist_editor",
        column_config={
            "ticker": st.column_config.TextColumn("Ticker", required=True, max_chars=32),
            "company_name": st.column_config.TextColumn("Display name (optional)", max_chars=200),
        },
    )
    if st.button("Save watchlist to disk"):
        new_entries: list[WatchlistEntry] = []
        for _, row in edited_wl.iterrows():
            raw_t = row.get("ticker")
            if raw_t is None or (isinstance(raw_t, float) and pd.isna(raw_t)):
                continue
            t = str(raw_t).strip()
            if not t or t.lower() == "nan":
                continue
            raw_n = row.get("company_name")
            if raw_n is None or (isinstance(raw_n, float) and pd.isna(raw_n)):
                cn = None
            else:
                cn = str(raw_n).strip() or None
            try:
                new_entries.append(WatchlistEntry(ticker=t, company_name=cn))
            except ValueError:
                continue
        try:
            save_watchlist(settings.watchlist_path, new_entries)
            st.success(f"Saved **{len(new_entries)}** ticker(s) to `{settings.watchlist_path}`.")
            st.rerun()
        except Exception as exc:  # noqa: BLE001
            st.exception(exc)

    watchlist_extra = st.text_input(
        "Optional one-off tickers (comma-separated, merged with saved list for the next fetch only)",
        placeholder="e.g. TSLA",
        key="watchlist_extra_input",
    )
    extra_syms = [
        s.strip().upper()
        for s in watchlist_extra.replace(";", ",").split(",")
        if s.strip()
    ]
    saved_syms = symbols_for_ingest(load_watchlist(settings.watchlist_path))
    ingest_syms = merge_symbol_lists(saved_syms, extra_syms)
    st.caption(
        f"Next fetch will request **company-news** for: **{', '.join(ingest_syms) or '(none)'}** "
        f"({len(ingest_syms)} symbol(s))."
    )

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        fetch = st.button("Fetch from Finnhub & write cache", type="primary")
    with col_b:
        reload_only = st.button("Reload cache from disk")
    with col_c:
        reprocess = st.button("Re-run Phase 3 on cached data")

    if fetch:
        if not settings.finnhub_api_key:
            st.error("Set **FINNHUB_API_KEY** in `.env`.")
        else:
            try:
                with st.spinner("Calling Finnhub (this may take a few seconds)…"):
                    result = ingest_and_cache(settings, watchlist_symbols=ingest_syms)
                st.success(
                    f"Cached **{result.manifest.market_row_count}** market rows and "
                    f"**{result.manifest.company_row_count}** company rows "
                    f"for {result.manifest.window_start_date} → {result.manifest.window_end_date} (UTC). "
                    "Phase 3 dedupe + **importance_score** applied."
                )
            except Exception as exc:  # noqa: BLE001
                st.error(format_finnhub_error(exc))
                with st.expander("Technical details"):
                    st.exception(exc)

    if reload_only:
        st.info("Reloaded snapshot from disk (if present).")

    if reprocess:
        try:
            with st.spinner("Re-applying preprocessing…"):
                prep = reapply_preprocess_from_cache(settings)
            if prep is None:
                st.warning("No cache on disk to reprocess.")
            else:
                st.success("Phase 3 re-applied; Parquet and manifest updated.")
        except Exception as exc:  # noqa: BLE001
            st.exception(exc)

elif bundle is None:
    st.warning(
        f"No cache found under `{settings.cache_dir}`. "
        "Open **Ingestion** in the sidebar and run **Fetch from Finnhub & write cache** once."
    )
else:
    m = bundle.manifest
    bsig = f"{m.fetched_at.isoformat()}_{m.market_row_count}_{m.company_row_count}"
    if st.session_state.get("_bundle_sig") != bsig:
        st.session_state.pop("explore_result", None)
        st.session_state.pop("explore_error", None)
        st.session_state.pop("digest_markdown", None)
        st.session_state.pop("digest_error", None)
        st.session_state.pop("watchlist_sentiment_key", None)
        st.session_state.pop("watchlist_sentiment_df", None)
        st.session_state.pop("data_card_sum_key", None)
        st.session_state.pop("data_card_sum_df", None)
        st.session_state.pop("wl_card_sum_key", None)
        st.session_state.pop("wl_card_sum_df", None)
        st.session_state["_bundle_sig"] = bsig

    if page == "Data & metadata":
        st.subheader("Cached snapshot")
        snap = {
            "fetched_at": m.fetched_at.isoformat(),
            "window_utc": f"{m.window_start_date} → {m.window_end_date}",
            "market_categories": m.market_categories,
            "watchlist_symbols": m.watchlist_symbols,
            "market_row_count": m.market_row_count,
            "company_row_count": m.company_row_count,
        }
        if m.preprocess:
            snap["preprocess"] = m.preprocess
        st.json(snap)
        feed_kind = st.radio(
            "News feed",
            ("Market (`/news`)", "Company (`/company-news`)"),
            horizontal=True,
            key="data_feed_kind",
        )
        base_df = bundle.market_news if feed_kind.startswith("Market") else bundle.company_news
        heading = "Market news" if feed_kind.startswith("Market") else "Company news"
        cds = card_summary_db_path(settings)
        cstats = card_summary_cache_stats(cds)
        st.caption(f"Card-summary cache (`{cds.name}`): **{cstats['rows']}** row(s).")
        data_card_sig = (
            f"{bsig}|{feed_kind}|{settings.ollama_model_classification}|"
            f"{CARD_SUMMARY_PROMPT_VERSION}|{settings.ollama_card_summary_temperature}|"
            f"{settings.ollama_card_summary_structured_method}"
        )
        run_data_cards = st.button(
            "Generate / refresh AI card summaries (Ollama)",
            key=f"btn_data_card_{'mkt' if feed_kind.startswith('Market') else 'co'}",
            help="Two-sentence preview plus an expandable long summary per article; SQLite-cached.",
        )
        if run_data_cards:
            try:
                with st.spinner("Summarizing articles (skips cache hits)…"):
                    enriched = _enrich_card_summaries_with_progress(base_df, settings)
                st.session_state["data_card_sum_key"] = data_card_sig
                st.session_state["data_card_sum_df"] = enriched
                n_ok = count_nonempty_card_shorts(enriched)
                n_all = len(enriched)
                if n_all and n_ok == 0:
                    st.warning(
                        "Card summarization finished, but **no rows** received non-empty AI short text. "
                        "Check that **Ollama** is running, model supports **structured output**, and "
                        f"`{settings.ollama_model_classification}` is pulled locally."
                    )
                elif n_ok:
                    st.success(
                        f"AI card summaries are available for **{n_ok}** of **{n_all}** rows "
                        "(others may lack `external_id` or failed generation — see logs)."
                    )
            except Exception as exc:  # noqa: BLE001
                st.error(format_ollama_client_error(exc))
                with st.expander("Technical details"):
                    st.exception(exc)

        disp_df = base_df
        if (
            st.session_state.get("data_card_sum_key") == data_card_sig
            and "data_card_sum_df" in st.session_state
        ):
            disp_df = st.session_state["data_card_sum_df"]
        if not disp_df.empty:
            if "card_summary_2" not in disp_df.columns:
                st.info(
                    "Feed cards show **raw Finnhub snippets** until you click **Generate / refresh AI "
                    "card summaries** (this is separate from any digest or sentiment step). "
                    "Then each card gets a **two-sentence AI summary** and a **Read more** section."
                )
            elif count_nonempty_card_shorts(disp_df) == 0:
                st.warning(
                    "The table has `card_summary_2` but **no non-empty AI short text**. "
                    "Click **Generate / refresh** again after fixing Ollama, or clear bad cache rows."
                )
        st.markdown(UI_CARD_SUMMARY_DISCLAIMER)
        st.markdown(f"##### {heading}")
        render_news_feed(
            disp_df,
            max_rows=300,
            show_sentiment=False,
            empty_message="No articles in cache.",
        )

    elif page == "Watchlist feed":
        st.caption(
            "Articles from cached **company-news** rows, filtered to your **saved** tickers "
            f"(`{settings.watchlist_path}`). One-off tickers from the fetch form are not used here."
        )
        wl_syms = symbols_for_ingest(load_watchlist(settings.watchlist_path))
        view = filter_company_news_for_watchlist(bundle.company_news, wl_syms)
        sdb = sentiment_db_path(settings)
        stats = sentiment_cache_stats(sdb)
        st.caption(f"Sentiment cache (`{sdb.name}`): **{stats['rows']}** row(s).")
        if not wl_syms:
            st.warning(
                "No tickers on disk yet. Add rows in **Ingestion** and click **Save watchlist to disk**, "
                "then fetch."
            )
        st.metric("Rows (saved watchlist)", len(view))
        if view.empty:
            st.info("No company rows in cache for the saved watchlist (fetch after saving tickers).")
        else:
            sent_key = (
                f"{bsig}|{settings.ollama_model_classification}|"
                f"{settings.ollama_sentiment_temperature}|{SENTIMENT_PROMPT_VERSION}|"
                f"{','.join(sorted(wl_syms))}"
            )
            cds = card_summary_db_path(settings)
            cstats = card_summary_cache_stats(cds)
            st.caption(f"Card-summary cache (`{cds.name}`): **{cstats['rows']}** row(s).")
            run_sent = st.button(
                "Run / refresh sentiment labels (Ollama)",
                type="primary",
                key="btn_watchlist_sentiment",
                help=f"Uses model `{settings.ollama_model_classification}`. Cached per article+ticker+model.",
            )
            st.caption("**Step 1** — required before AI card summaries on this page.")
            if run_sent:
                try:
                    with st.spinner("Classifying articles (skips cache hits)…"):
                        enriched = enrich_watchlist_dataframe_with_sentiment(view, settings)
                    st.session_state["watchlist_sentiment_key"] = sent_key
                    st.session_state["watchlist_sentiment_df"] = enriched
                    st.session_state.pop("wl_card_sum_key", None)
                    st.session_state.pop("wl_card_sum_df", None)
                except Exception as exc:  # noqa: BLE001
                    st.error(format_ollama_client_error(exc))
                    with st.expander("Technical details"):
                        st.exception(exc)

            disp = view.copy()
            if (
                st.session_state.get("watchlist_sentiment_key") == sent_key
                and "watchlist_sentiment_df" in st.session_state
            ):
                disp = st.session_state["watchlist_sentiment_df"]

            sentiment_ready = (
                st.session_state.get("watchlist_sentiment_key") == sent_key
                and "watchlist_sentiment_df" in st.session_state
            )

            st.subheader("Tone overview by ticker")
            st.markdown(UI_ANALYST_CONSENSUS_DISCLAIMER)
            st.caption(
                "**News +/− share** = positives among ±-labeled articles only (neutral unchanged). "
                "**Analyst view** = latest Finnhub period: BUY if buy-side beats sell-side by >20% of total opinions, "
                "SELL if sell-side wins by that margin, else HOLD."
            )
            rdb = recommendation_db_path(settings)
            rstats = recommendation_cache_stats(rdb)
            st.caption(f"Analyst consensus cache (`{rdb.name}`): **{rstats['rows']}** symbol(s).")
            refresh_analyst = st.button(
                "Refresh analyst consensus (Finnhub)",
                key="btn_wl_refresh_analyst",
                help="Re-fetches recommendation trends for every watchlist ticker (uses API quota).",
            )
            tone_df = watchlist_tone_summary(disp, wl_syms)
            if not tone_df.empty:
                spin_msg = "Refreshing Finnhub analyst data…" if refresh_analyst else "Loading Finnhub analyst data…"
                with st.spinner(spin_msg):
                    tone_show = attach_analyst_consensus_to_tone_df(
                        tone_df, settings, refresh=refresh_analyst
                    )
                show = tone_show.copy()
                show["Positive share (+/−)"] = show["pos_share"].apply(
                    lambda x: f"{x:.0%}" if pd.notna(x) else "—"
                )
                show_tbl = show.rename(
                    columns={
                        "ticker": "Ticker",
                        "analyst_consensus": "Analyst view",
                        "articles": "Articles",
                        "positive": "Positive",
                        "negative": "Negative",
                        "neutral": "Neutral",
                        "unlabeled": "Unlabeled",
                    }
                )
                show_tbl = show_tbl[
                    [
                        "Ticker",
                        "Analyst view",
                        "Articles",
                        "Positive",
                        "Negative",
                        "Neutral",
                        "Unlabeled",
                        "Positive share (+/−)",
                    ]
                ]
                _render_watchlist_tone_table(show_tbl)
                if tone_df["pos_share"].notna().any():
                    st.caption("**News tone** (article-level sentiment, not analyst ratings)")
                    bars = st.columns(len(tone_df))
                    for i, (_, r) in enumerate(tone_df.iterrows()):
                        with bars[i]:
                            st.caption(f"**{r['ticker']}**")
                            if pd.notna(r["pos_share"]):
                                st.progress(float(r["pos_share"]))
                                st.caption(f"+{int(r['positive'])} / −{int(r['negative'])}")
                            else:
                                st.caption("—")

            st.subheader("AI card summaries")
            st.caption(
                "**Step 2** — after sentiment. Only **positive** and **negative** rows are sent to Ollama; "
                "neutral and unlabeled are skipped."
            )
            use_wl_full_article = st.checkbox(
                "Use **full article** from publisher URL (Selenium) for ± summaries",
                value=False,
                key="wl_use_full_article_cards",
                help="Fetches each article page, extracts text, then asks the model. Requires pip install -e \".[full_article]\" and Chrome.",
            )
            if use_wl_full_article:
                st.markdown(UI_CARD_FULL_ARTICLE_DISCLAIMER)
                fa_msg = full_article_dependencies_message()
                if fa_msg:
                    st.info(f"{fa_msg} Until then, summaries use the **Finnhub snippet** only (same as leaving the box unchecked).")
            wl_card_sig = (
                f"{bsig}|wl|{settings.ollama_model_classification}|"
                f"{CARD_SUMMARY_PROMPT_VERSION}|{settings.ollama_card_summary_temperature}|"
                f"{settings.ollama_card_summary_structured_method}|"
                f"{CARD_FULL_ARTICLE_PROMPT_VERSION}|fa:{int(use_wl_full_article)}|"
                f"{','.join(sorted(wl_syms))}"
            )
            run_wl_cards = st.button(
                "Generate / refresh AI card summaries (Ollama)",
                key="btn_wl_card_sum",
                disabled=not sentiment_ready,
                help="Enabled after **Run / refresh sentiment** for this snapshot. Only **±** rows call the model.",
            )
            if not sentiment_ready:
                st.info("Run **Run / refresh sentiment labels** first; card summaries depend on those labels.")
            if run_wl_cards and sentiment_ready:
                try:
                    with st.spinner("Summarizing articles (skips cache hits)…"):
                        enriched_cards = _enrich_card_summaries_with_progress(
                            disp,
                            settings,
                            summarize_only_polar_sentiment=True,
                            use_full_article_for_polar=use_wl_full_article,
                        )
                    st.session_state["wl_card_sum_key"] = wl_card_sig
                    st.session_state["wl_card_sum_df"] = enriched_cards
                    n_ok = count_nonempty_card_shorts(enriched_cards)
                    n_all = len(enriched_cards)
                    n_eligible = count_rows_eligible_for_polar_card_summary(disp)
                    if n_all and n_ok == 0:
                        if n_eligible == 0:
                            st.info(
                                "There are **no positive or negative** articles in this view, so nothing was sent "
                                "to Ollama. Card text is only generated for **±** labels."
                            )
                        else:
                            st.warning(
                                "Card summarization finished, but **no ± rows** received non-empty AI short text "
                                f"(**{n_eligible}** were sent to the model). Check **Ollama** is running, "
                                "try `OLLAMA_CARD_SUMMARY_STRUCTURED_METHOD=json_schema` if your Ollama version "
                                "supports structured outputs, or switch to another model — see logs for errors."
                            )
                    elif n_ok:
                        st.success(
                            f"AI card summaries for **{n_ok}** **positive / negative** row(s) with text "
                            f"(**{n_all}** rows in view; neutral and unlabeled skipped)."
                        )
                except Exception as exc:  # noqa: BLE001
                    st.error(format_ollama_client_error(exc))
                    with st.expander("Technical details"):
                        st.exception(exc)

            disp_feed = disp
            if (
                st.session_state.get("wl_card_sum_key") == wl_card_sig
                and "wl_card_sum_df" in st.session_state
            ):
                disp_feed = st.session_state["wl_card_sum_df"]

            st.markdown(UI_SENTIMENT_DISCLAIMER)
            st.markdown(UI_CARD_SUMMARY_DISCLAIMER)
            if not disp_feed.empty:
                if "card_summary_2" not in disp_feed.columns:
                    st.info(
                        "Cards show **raw Finnhub snippets** until you use **AI card summaries** → "
                        "**Generate / refresh** (after sentiment). Only **±** rows get model copy; **Read more** is "
                        "for **±** only."
                    )
                elif count_nonempty_card_shorts(disp_feed) == 0:
                    n_elig = count_rows_eligible_for_polar_card_summary(disp_feed)
                    if n_elig == 0:
                        st.info(
                            "Every `card_summary_2` cell is blank because there are **no positive/negative** rows in "
                            "this table — summaries are not generated for neutral or unlabeled items."
                        )
                    else:
                        st.warning(
                            "`card_summary_2` exists but **no ± row** has non-empty AI text. "
                            "Check Ollama logs, try `OLLAMA_CARD_SUMMARY_STRUCTURED_METHOD=json_schema` or "
                            "`json_mode`, then click **Generate / refresh** again."
                        )
            st.markdown("##### Feed")
            st.caption("Show articles by **sentiment** (uses labels from *Run / refresh sentiment*).")
            fp, fn, fu = st.columns(3)
            with fp:
                show_pos = st.checkbox("Positive", value=True, key="wl_feed_filter_positive")
            with fn:
                show_neg = st.checkbox("Negative", value=True, key="wl_feed_filter_negative")
            with fu:
                show_neu = st.checkbox("Neutral", value=True, key="wl_feed_filter_neutral")
            wants: list[str] = [
                name
                for name, on in (
                    ("positive", show_pos),
                    ("negative", show_neg),
                    ("neutral", show_neu),
                )
                if on
            ]
            if not wants:
                st.warning("Select **at least one** sentiment above — the feed list is empty until you do.")
            disp_for_feed = filter_dataframe_by_sentiment_labels(disp_feed, wants)
            if (
                "sentiment_label" in disp_feed.columns
                and not disp_feed.empty
                and wants
                and frozenset(wants) != frozenset(["positive", "negative", "neutral"])
            ):
                st.caption(f"**{len(disp_for_feed)}** article(s) after filter (**{len(disp_feed)}** before).")
            render_news_feed(
                disp_for_feed,
                max_rows=300,
                show_sentiment=True,
                empty_message="Nothing to show for this filter (or run sentiment first).",
            )

    elif page == "Publication frequency":
        st.caption(
            f"UTC window from manifest: **{m.window_start_date}** → **{m.window_end_date}** "
            f"(fetched {m.fetched_at.isoformat()})."
        )
        fig = publication_frequency_figure(
            bundle.market_news,
            bundle.company_news,
            title="Articles per day (UTC) — market vs company cache",
        )
        st.pyplot(fig, clear_figure=True)

    elif page == "Corpus exploration":
        dep_msg = explore_dependencies_message()
        if dep_msg:
            st.warning(dep_msg)
        default_model = (
            settings.hf_embedding_model or "sentence-transformers/all-MiniLM-L6-v2"
        )
        model_id = st.text_input(
            "Sentence-transformers model id",
            value=default_model,
            help="Used to encode title+summary before UMAP and k-means.",
        )
        corpus: CorpusChoice = st.selectbox(
            "Corpus",
            options=("both", "market", "company"),
            format_func=lambda x: {
                "both": "Market + company (combined)",
                "market": "Market news only",
                "company": "Company news only",
            }[x],
        )
        n_clusters = st.slider("k-means clusters (max)", min_value=2, max_value=12, value=6)
        compute = st.button("Compute embeddings + UMAP map", type="primary")

        if compute:
            if dep_msg:
                st.session_state["explore_error"] = dep_msg
                st.session_state.pop("explore_result", None)
            else:
                try:
                    with st.spinner("Encoding corpus (CPU; first run may download weights)…"):
                        res = run_exploration(
                            bundle.market_news,
                            bundle.company_news,
                            which=corpus,
                            model_id=model_id.strip(),
                            n_clusters=n_clusters,
                        )
                    st.session_state["explore_result"] = res
                    st.session_state.pop("explore_error", None)
                except Exception as exc:  # noqa: BLE001
                    st.session_state["explore_error"] = str(exc)
                    st.session_state.pop("explore_result", None)

        err = st.session_state.get("explore_error")
        if err:
            st.error(err)

        res = st.session_state.get("explore_result")
        if res is not None:
            fig2 = exploration_scatter_figure(
                res,
                title=f"UMAP 2D — {corpus} — {res.model_id}",
            )
            st.pyplot(fig2, clear_figure=True)
            preview = st.expander("Titles and clusters", expanded=False)
            with preview:
                tbl = pd.DataFrame(
                    {
                        "title": res.titles,
                        "slice": res.corpus_slice,
                        "cluster": res.cluster_labels,
                    }
                )
                st.dataframe(tbl, use_container_width=True, height=320)

    elif page == "Weekly digest":
        st.markdown(UI_DIGEST_DISCLAIMER)
        st.caption(
            f"Model **{settings.ollama_model_digest}** @ `{settings.ollama_base_url}` — "
            f"corpus: cached **market** rows only (max {settings.digest_max_articles} articles, "
            f"~{settings.digest_max_chars} chars)."
        )
        win = f"{m.window_start_date} → {m.window_end_date}"
        gen_digest = st.button("Generate weekly digest", type="primary", key="btn_digest")
        if gen_digest:
            try:
                with st.spinner("Calling Ollama (local)…"):
                    md = generate_weekly_market_digest(
                        settings,
                        bundle.market_news,
                        window_label=win,
                    )
                st.session_state["digest_markdown"] = md
                st.session_state.pop("digest_error", None)
            except Exception as exc:  # noqa: BLE001
                st.session_state["digest_error"] = format_ollama_client_error(exc)
                st.session_state.pop("digest_markdown", None)

        if err_d := st.session_state.get("digest_error"):
            st.error(err_d)
        if md_out := st.session_state.get("digest_markdown"):
            render_digest_card_feed(md_out)

st.divider()
st.caption(
    "Informational tool only — not financial advice."
)
