"""Optional corpus exploration: sentence embeddings + UMAP + k-means (Phase 4)."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

CorpusChoice = Literal["market", "company", "both"]


def explore_dependencies_message() -> str | None:
    """Return pip install hint if optional deps are missing.

    Uses ``importlib.util.find_spec`` only — a real ``import sentence_transformers``
    loads ``transformers`` into ``sys.modules``, and Streamlit's file watcher then
    introspects that tree and can spam errors when optional ``torchvision`` is absent.
    """
    missing: list[str] = []
    if importlib.util.find_spec("sentence_transformers") is None:
        missing.append("sentence-transformers")
    if importlib.util.find_spec("umap") is None:
        missing.append("umap-learn")
    if importlib.util.find_spec("sklearn") is None:
        missing.append("scikit-learn")
    if not missing:
        return None
    return "Missing: " + ", ".join(missing) + '. Install: pip install -e ".[explore]"'


def build_exploration_frame(
    market_df: pd.DataFrame,
    company_df: pd.DataFrame,
    which: CorpusChoice,
) -> pd.DataFrame:
    """Concatenate cached tables with a stable text column for encoding."""
    parts: list[pd.DataFrame] = []
    if which in ("market", "both") and not market_df.empty:
        parts.append(market_df.assign(_corpus_slice="market_news"))
    if which in ("company", "both") and not company_df.empty:
        parts.append(company_df.assign(_corpus_slice="company_news"))
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True)
    out["_text"] = (
        out["title"].astype(str).str.strip() + " " + out["summary"].astype(str).str.strip()
    ).str.strip()
    return out


def _encode_texts(texts: list[str], model_id: str) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_id)
    emb = np.asarray(
        model.encode(
            texts,
            batch_size=32,
            show_progress_bar=False,
            convert_to_numpy=True,
        ),
        dtype=np.float32,
    )
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-12, None)
    return emb / norms


def _umap_2d(emb: np.ndarray, *, random_state: int = 42) -> np.ndarray:
    from umap import UMAP

    n = emb.shape[0]
    n_neighbors = min(15, max(2, n - 1))
    reducer = UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=0.1,
        metric="cosine",
        random_state=random_state,
    )
    return np.asarray(reducer.fit_transform(emb), dtype=np.float32)


def _kmeans_labels(emb: np.ndarray, k: int, *, random_state: int = 42) -> np.ndarray:
    from sklearn.cluster import KMeans

    k_eff = max(1, min(k, emb.shape[0]))
    if k_eff == 1 or emb.shape[0] <= 1:
        return np.zeros(emb.shape[0], dtype=np.int32)
    km = KMeans(n_clusters=k_eff, random_state=random_state, n_init=10)
    return km.fit_predict(emb).astype(np.int32)


@dataclass
class ExplorationResult:
    xy: np.ndarray
    cluster_labels: np.ndarray
    titles: list[str]
    corpus_slice: list[str]
    model_id: str


def run_exploration(
    market_df: pd.DataFrame,
    company_df: pd.DataFrame,
    *,
    which: CorpusChoice,
    model_id: str,
    n_clusters: int,
    random_state: int = 42,
) -> ExplorationResult:
    msg = explore_dependencies_message()
    if msg:
        raise ImportError(msg)
    frame = build_exploration_frame(market_df, company_df, which)
    if frame.empty or len(frame) < 3:
        raise ValueError("Need at least 3 articles in the selected corpus for UMAP.")
    texts = frame["_text"].tolist()
    titles = frame["title"].astype(str).tolist()
    slices = frame["_corpus_slice"].astype(str).tolist()
    emb = _encode_texts(texts, model_id)
    xy = _umap_2d(emb, random_state=random_state)
    labels = _kmeans_labels(emb, n_clusters, random_state=random_state)
    return ExplorationResult(
        xy=xy,
        cluster_labels=labels,
        titles=titles,
        corpus_slice=slices,
        model_id=model_id,
    )


def exploration_scatter_figure(result: ExplorationResult, *, title: str) -> "Figure":
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 6))
    scatter = ax.scatter(
        result.xy[:, 0],
        result.xy[:, 1],
        c=result.cluster_labels,
        cmap="tab10",
        alpha=0.75,
        s=36,
    )
    ax.set_title(title)
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    fig.colorbar(scatter, ax=ax, label="k-means cluster")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig
