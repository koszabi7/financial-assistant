"""Text normalization, deduplication, optional embedding dedupe, importance."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

import numpy as np
import pandas as pd

from market_digest.config import Settings

_HTML_TAG = re.compile(r"<[^>]+>")
_WS = re.compile(r"\s+")
_NON_WORD = re.compile(r"[^\w\s]", flags=re.UNICODE)

_SOURCE_WEIGHT: dict[str, float] = {
    "reuters": 1.15,
    "bloomberg": 1.15,
    "financial times": 1.1,
    "wall street journal": 1.1,
    "wsj": 1.1,
    "cnbc": 1.05,
    "yahoo": 1.0,
    "seeking alpha": 0.95,
}


def strip_html_tags(text: str) -> str:
    return _HTML_TAG.sub(" ", text or "")


def collapse_whitespace(text: str) -> str:
    return _WS.sub(" ", (text or "").strip())


def normalize_cell(text: str) -> str:
    return collapse_whitespace(strip_html_tags(text))


def canonical_url(url: str) -> str:
    """Stable URL for dedupe: lower host, trimmed path, strip utm_* query keys."""
    raw = (url or "").strip()
    if not raw:
        return ""
    try:
        p = urlparse(raw if "://" in raw else f"https://{raw}")
    except ValueError:
        return raw.lower()
    scheme = (p.scheme or "https").lower()
    netloc = p.netloc.lower()
    path = (p.path or "").rstrip("/")
    query = ""
    if p.query:
        qs = parse_qs(p.query, keep_blank_values=True)
        filtered = {
            k: v for k, v in qs.items() if not k.lower().startswith("utm_")
        }
        if filtered:
            query = urlencode(filtered, doseq=True)
    return urlunparse((scheme, netloc, path, "", query, ""))


def normalize_title_for_dedupe(title: str) -> str:
    t = _NON_WORD.sub(" ", (title or "").lower())
    return _WS.sub(" ", t).strip()


def _source_weight(source: str) -> float:
    key = (source or "").strip().lower()
    return _SOURCE_WEIGHT.get(key, 1.0)


def add_importance_score(
    df: pd.DataFrame,
    *,
    ref: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Heuristic importance: source weight × recency (newer higher)."""
    if df.empty or "published_at" not in df.columns:
        return df
    out = df.copy()
    ref_ts = ref if ref is not None else pd.Timestamp.now(tz="UTC")
    pub = pd.to_datetime(out["published_at"], utc=True)
    hours_old = (ref_ts - pub).dt.total_seconds().clip(lower=0) / 3600.0
    recency = 1.0 / (1.0 + hours_old / 24.0)
    sw = out["source"].astype(str).map(_source_weight)
    out["importance_score"] = (sw * recency).astype("float64")
    return out


@dataclass
class TablePreprocessStats:
    rows_in: int
    dropped_duplicate_url: int
    dropped_duplicate_title_day: int
    dropped_near_duplicate_embedding: int
    rows_out: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _embedding_encode(texts: list[str], model_id: str) -> np.ndarray:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Embedding dedupe requires the embeddings extra: "
            "`pip install -e \".[embeddings]\"`"
        ) from exc
    model = SentenceTransformer(model_id)
    emb = np.asarray(
        model.encode(
            texts,
            batch_size=64,
            show_progress_bar=False,
            convert_to_numpy=True,
        ),
        dtype=np.float32,
    )
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-12, None)
    return emb / norms


def _dedupe_embedding_greedy(
    df: pd.DataFrame,
    *,
    model_id: str,
    threshold: float,
) -> tuple[pd.DataFrame, int]:
    """Keep newest first; drop rows whose embedding is too similar to any kept row."""
    if df.empty:
        return df, 0
    work = df.reset_index(drop=True)
    texts = (
        work["title"].astype(str).str.strip() + " " + work["summary"].astype(str).str.strip()
    ).tolist()
    emb = _embedding_encode(texts, model_id)
    if emb.size == 0:
        return work, 0
    ts = pd.to_datetime(work["published_at"], utc=True).astype("int64").to_numpy()
    order = np.argsort(-ts)
    kept_rows: list[int] = []
    kept_emb: list[np.ndarray] = []
    dropped = 0
    for pos in order:
        e = emb[pos]
        if not kept_emb:
            kept_rows.append(int(pos))
            kept_emb.append(e)
            continue
        mat = np.stack(kept_emb, axis=0)
        sims = mat @ e
        if float(np.max(sims)) >= threshold:
            dropped += 1
        else:
            kept_rows.append(int(pos))
            kept_emb.append(e)
    out = work.iloc[sorted(kept_rows)].copy()
    out = out.sort_values("published_at", ascending=False, kind="mergesort")
    return out.reset_index(drop=True), dropped


def preprocess_article_table(
    df: pd.DataFrame,
    settings: Settings,
    *,
    apply_embedding_dedupe: bool,
) -> tuple[pd.DataFrame, TablePreprocessStats]:
    """Normalize text, rule dedupe, optional embedding near-dedupe, importance score."""
    rows_in = int(len(df))
    if df.empty:
        empty = df.copy()
        stats = TablePreprocessStats(
            rows_in=0,
            dropped_duplicate_url=0,
            dropped_duplicate_title_day=0,
            dropped_near_duplicate_embedding=0,
            rows_out=0,
        )
        return empty, stats

    out = df.copy()
    for col in ("title", "summary"):
        if col in out.columns:
            out[col] = out[col].map(lambda x: normalize_cell(str(x)))

    before_url = len(out)
    if "url" in out.columns:
        out["__url_canonical"] = out["url"].map(canonical_url)
        out = out.sort_values("published_at", ascending=False, kind="mergesort")
        if "symbol_requested" in out.columns and out["symbol_requested"].notna().any():
            subset = ["symbol_requested", "__url_canonical"]
            out = out.drop_duplicates(subset=subset, keep="first")
        else:
            out = out.drop_duplicates(subset=["__url_canonical"], keep="first")
        dropped_url = before_url - len(out)
    else:
        dropped_url = 0

    before_title = len(out)
    out["__title_key"] = out["title"].map(normalize_title_for_dedupe)
    out["__day"] = pd.to_datetime(out["published_at"], utc=True).dt.floor("D")
    if "symbol_requested" in out.columns and out["symbol_requested"].notna().any():
        out = out.drop_duplicates(
            subset=["symbol_requested", "__title_key", "__day"],
            keep="first",
        )
    else:
        out = out.drop_duplicates(subset=["__title_key", "__day"], keep="first")
    dropped_title = before_title - len(out)

    out = out.drop(columns=[c for c in ("__url_canonical", "__title_key", "__day") if c in out])

    dropped_emb = 0
    if (
        apply_embedding_dedupe
        and settings.hf_embedding_model
        and len(out) > 1
    ):
        out, dropped_emb = _dedupe_embedding_greedy(
            out,
            model_id=settings.hf_embedding_model,
            threshold=float(settings.embedding_dedupe_threshold),
        )

    out = add_importance_score(out)
    rows_out = int(len(out))
    stats = TablePreprocessStats(
        rows_in=rows_in,
        dropped_duplicate_url=dropped_url,
        dropped_duplicate_title_day=dropped_title,
        dropped_near_duplicate_embedding=dropped_emb,
        rows_out=rows_out,
    )
    return out.reset_index(drop=True), stats


def preprocess_both_tables(
    market_df: pd.DataFrame,
    company_df: pd.DataFrame,
    settings: Settings,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run preprocess on market + company frames; return stats dict for manifest."""
    use_emb = bool(settings.hf_embedding_model) and settings.embedding_dedupe_enabled
    m_df, m_stats = preprocess_article_table(
        market_df, settings, apply_embedding_dedupe=use_emb
    )
    c_df, c_stats = preprocess_article_table(
        company_df, settings, apply_embedding_dedupe=use_emb
    )
    stats = {
        "embedding_model": settings.hf_embedding_model if use_emb else None,
        "embedding_threshold": settings.embedding_dedupe_threshold if use_emb else None,
        "market": m_stats.to_dict(),
        "company": c_stats.to_dict(),
    }
    return m_df, c_df, stats


def reapply_preprocess_from_cache(settings: Settings) -> dict[str, Any] | None:
    """Re-run preprocess on the Parquet snapshot under ``settings.cache_dir`` (no Finnhub calls)."""
    from market_digest.cache import read_cache, write_cache

    bundle = read_cache(settings.cache_dir)
    if bundle is None:
        return None
    m_raw = bundle.market_news.copy()
    c_raw = bundle.company_news.copy()
    n_m, n_c = len(m_raw), len(c_raw)
    m_df, c_df, prep = preprocess_both_tables(m_raw, c_raw, settings)
    prep["market_rows_raw"] = n_m
    prep["company_rows_raw"] = n_c
    manifest = bundle.manifest.model_copy(
        update={
            "market_row_count": len(m_df),
            "company_row_count": len(c_df),
            "preprocess": prep,
        }
    )
    write_cache(
        settings.cache_dir,
        market_df=m_df,
        company_df=c_df,
        manifest=manifest,
    )
    return prep
