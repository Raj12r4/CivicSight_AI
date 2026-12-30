"""Semantic retrieval module for CivicSight AI (Phase 4).

Uses the saved FAISS index and aligned chunk metadata created by
`src/rag/vector_store.py` to retrieve the top-k most relevant municipal
guideline excerpts for a natural-language query.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Sequence, Union

from app.config import EMBEDDING_MODEL_NAME, FAISS_INDEX_PATH, FAISS_METADATA_PATH
from src.rag.vector_store import (
    VectorStoreError,
    _normalize_embeddings,
    load_embedding_model,
    load_vector_store,
)

DEFAULT_TOP_K = 5


class RetrievalError(Exception):
    """Raised when semantic retrieval cannot be completed."""


@dataclass
class RetrievedChunk:
    """A single municipal guideline chunk returned by semantic search."""

    rank: int
    text: str
    filename: str
    document_id: str
    chunk_id: int
    score: float


def build_rag_query(
    issue_category: str,
    user_description: str = "",
    observations: Optional[Sequence[str]] = None,
    custom_issue_label: Optional[str] = None,
) -> str:
    """Construct a semantic search query from category, description, and observations."""
    parts: List[str] = []
    category = (issue_category or "").strip()
    custom_label = (custom_issue_label or "").strip()

    if category == "other" and custom_label:
        parts.append(f"Municipal guidelines for {custom_label}.")
    elif category:
        parts.append(f"Municipal guidelines for {category}.")

    description = (user_description or "").strip()
    if description:
        parts.append(description)

    if observations:
        clean_obs = [obs.strip() for obs in observations if obs and obs.strip()]
        if clean_obs:
            parts.append("Observed: " + "; ".join(clean_obs[:3]))

    return " ".join(parts).strip()


def retrieve_relevant_chunks(
    query: str,
    *,
    top_k: int = DEFAULT_TOP_K,
    min_score: Optional[float] = None,
    index_path: Optional[Union[str, Path]] = None,
    metadata_path: Optional[Union[str, Path]] = None,
    model_name: str = EMBEDDING_MODEL_NAME,
    embedding_model: Any = None,
) -> List[RetrievedChunk]:
    """Retrieve the top-k most relevant municipal guideline chunks for `query`.

    Args:
        query: Natural-language search text.
        top_k: Number of results to return (default: 5).
        min_score: Optional minimum cosine similarity threshold (e.g. 0.45).
            Since FAISS uses `IndexFlatIP` on L2-normalized vectors, scores
            represent cosine similarity in [-1.0, 1.0].
        index_path: Optional override path for the saved FAISS index file.
        metadata_path: Optional override path for the saved metadata JSON file.
        model_name: Embedding model name (defaults to `all-MiniLM-L6-v2`).
        embedding_model: Optional pre-loaded embedding model (useful for caching/tests).

    Returns:
        List of `RetrievedChunk` objects ordered from highest to lowest similarity.
    """
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        raise RetrievalError("Search query cannot be empty.")

    if top_k <= 0:
        raise RetrievalError("top_k must be a positive integer.")

    target_index_path = Path(index_path) if index_path else Path(FAISS_INDEX_PATH)
    target_metadata_path = Path(metadata_path) if metadata_path else Path(FAISS_METADATA_PATH)

    try:
        index, metadata = load_vector_store(
            index_path=target_index_path,
            metadata_path=target_metadata_path,
        )
    except VectorStoreError as exc:
        raise RetrievalError(str(exc)) from exc

    chunks_meta = metadata.get("chunks", [])
    if index.ntotal == 0 or not chunks_meta:
        return []

    model = embedding_model if embedding_model is not None else load_embedding_model(model_name)

    try:
        raw_query_vec = model.encode(
            [cleaned_query],
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        query_vec = _normalize_embeddings(raw_query_vec)
    except Exception as exc:
        raise RetrievalError(f"Failed to embed search query: {exc}") from exc

    k = min(int(top_k), int(index.ntotal))
    scores, indices = index.search(query_vec, k)

    results: List[RetrievedChunk] = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0 or idx >= len(chunks_meta):
            continue
        score_val = float(score)
        if min_score is not None and score_val < min_score:
            continue
        meta = chunks_meta[idx]
        results.append(
            RetrievedChunk(
                rank=len(results) + 1,
                text=meta["text"],
                filename=meta["filename"],
                document_id=meta["document_id"],
                chunk_id=int(meta["chunk_id"]),
                score=score_val,
            )
        )

    return results
