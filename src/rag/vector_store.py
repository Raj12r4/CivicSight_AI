"""FAISS vector store and embedding generation for CivicSight AI (Phase 4).

Reads processed municipal document chunks via `list_processed_documents()`,
generates normalized embeddings using `all-MiniLM-L6-v2`, builds a fresh
FAISS cosine-similarity index (`IndexFlatIP`), and saves both the index and
strictly aligned chunk metadata inside `data/vector_store/`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np

from app.config import (
    EMBEDDING_MODEL_NAME,
    FAISS_INDEX_PATH,
    FAISS_METADATA_PATH,
    PROCESSED_DOCS_DIR,
)
from src.rag.document_processor import ProcessedDocument, list_processed_documents


class VectorStoreError(Exception):
    """Base exception for embedding generation and FAISS vector store errors."""


class NoDocumentsToIndexError(VectorStoreError):
    """Raised when no valid processed document chunks are available to index."""


@dataclass
class IndexBuildResult:
    """Summary returned after building and saving a FAISS vector index."""

    num_chunks: int
    num_documents: int
    embedding_dimension: int
    model_name: str
    index_path: str
    metadata_path: str
    index_size_bytes: int
    built_at: str


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def load_embedding_model(model_name: str = EMBEDDING_MODEL_NAME) -> Any:
    """Load the Sentence Transformers embedding model."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def collect_chunk_records(
    documents: Sequence[ProcessedDocument],
) -> Tuple[List[str], List[dict]]:
    """Extract parallel (texts, metadata_records) lists from processed documents.

    Each metadata entry preserves `document_id`, `filename`, `chunk_id`, and
    `text`, strictly aligned with the corresponding vector row in FAISS.
    """
    texts: List[str] = []
    metadata_records: List[dict] = []
    seen_keys = set()

    for doc in documents:
        if not doc or not getattr(doc, "chunks", None):
            continue
        for chunk in doc.chunks:
            chunk_text = (chunk.text or "").strip()
            if not chunk_text:
                continue

            # Guard against duplicate (document_id, chunk_id) entries.
            dedupe_key = (doc.document_id, chunk.chunk_id)
            if dedupe_key in seen_keys:
                continue
            seen_keys.add(dedupe_key)

            texts.append(chunk_text)
            metadata_records.append(
                {
                    "document_id": doc.document_id,
                    "filename": doc.filename,
                    "chunk_id": chunk.chunk_id,
                    "text": chunk_text,
                }
            )

    return texts, metadata_records


def _normalize_embeddings(vectors: np.ndarray) -> np.ndarray:
    """Convert embeddings to contiguous float32 and L2-normalize for cosine search."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise VectorStoreError("Generated embeddings must be a non-empty 2D array.")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return np.ascontiguousarray(arr / norms, dtype=np.float32)


def build_vector_store(
    *,
    processed_dir: Optional[Union[str, Path]] = None,
    index_path: Optional[Union[str, Path]] = None,
    metadata_path: Optional[Union[str, Path]] = None,
    model_name: str = EMBEDDING_MODEL_NAME,
    embedding_model: Any = None,
    batch_size: int = 32,
) -> IndexBuildResult:
    """Build a fresh FAISS index and aligned metadata JSON from processed chunks.

    Rebuilding always creates a brand-new index from current processed documents
    and overwrites previous output files, preventing duplicate index entries.
    """
    import faiss

    target_processed_dir = Path(processed_dir) if processed_dir else Path(PROCESSED_DOCS_DIR)
    target_index_path = Path(index_path) if index_path else Path(FAISS_INDEX_PATH)
    target_metadata_path = Path(metadata_path) if metadata_path else Path(FAISS_METADATA_PATH)

    documents = list_processed_documents(target_processed_dir)
    if not documents:
        raise NoDocumentsToIndexError(
            f"No valid processed municipal documents found in '{target_processed_dir}'."
        )

    texts, metadata_records = collect_chunk_records(documents)
    if not texts:
        raise NoDocumentsToIndexError(
            "Processed documents were found, but they contain no non-empty text chunks."
        )

    model = embedding_model if embedding_model is not None else load_embedding_model(model_name)

    try:
        raw_embeddings = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
    except Exception as exc:
        raise VectorStoreError(f"Failed to generate chunk embeddings: {exc}") from exc

    embeddings = _normalize_embeddings(raw_embeddings)
    num_chunks, dimension = embeddings.shape

    if num_chunks != len(metadata_records):
        raise VectorStoreError(
            f"Alignment mismatch: generated {num_chunks} vectors for "
            f"{len(metadata_records)} metadata records."
        )

    # Create a fresh flat inner-product index (cosine similarity on normalized vectors).
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    # Ensure output directory exists and save index + metadata atomically.
    target_index_path.parent.mkdir(parents=True, exist_ok=True)
    target_metadata_path.parent.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(target_index_path))

    built_at = _utc_now_iso()
    metadata_payload = {
        "model_name": model_name,
        "embedding_dimension": int(dimension),
        "num_chunks": int(num_chunks),
        "num_documents": len({r["document_id"] for r in metadata_records}),
        "built_at": built_at,
        "chunks": metadata_records,
    }
    target_metadata_path.write_text(
        json.dumps(metadata_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return IndexBuildResult(
        num_chunks=int(num_chunks),
        num_documents=metadata_payload["num_documents"],
        embedding_dimension=int(dimension),
        model_name=model_name,
        index_path=str(target_index_path),
        metadata_path=str(target_metadata_path),
        index_size_bytes=target_index_path.stat().st_size,
        built_at=built_at,
    )


def load_vector_store(
    *,
    index_path: Optional[Union[str, Path]] = None,
    metadata_path: Optional[Union[str, Path]] = None,
) -> Tuple[Any, dict]:
    """Load a saved FAISS index and its aligned metadata payload from disk."""
    import faiss

    target_index_path = Path(index_path) if index_path else Path(FAISS_INDEX_PATH)
    target_metadata_path = Path(metadata_path) if metadata_path else Path(FAISS_METADATA_PATH)

    if not target_index_path.exists():
        raise VectorStoreError(f"FAISS index file not found: '{target_index_path}'.")
    if not target_metadata_path.exists():
        raise VectorStoreError(f"Metadata file not found: '{target_metadata_path}'.")

    index = faiss.read_index(str(target_index_path))
    metadata = json.loads(target_metadata_path.read_text(encoding="utf-8"))
    chunks = metadata.get("chunks", [])

    if index.ntotal != len(chunks):
        raise VectorStoreError(
            f"Index/metadata mismatch: FAISS has {index.ntotal} vectors but "
            f"metadata has {len(chunks)} chunk entries."
        )

    return index, metadata
