"""Unit tests for the Phase 4 semantic retriever module.

Uses a lightweight keyword-based fake embedding model so similarity ranking is
deterministic, fast, and runs offline without loading Hugging Face weights.
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.rag.document_processor import DocumentChunk, ProcessedDocument
from src.rag.retriever import (
    RetrievalError,
    RetrievedChunk,
    build_rag_query,
    retrieve_relevant_chunks,
)
from src.rag.vector_store import build_vector_store


class _KeywordEmbeddingModel:
    """Deterministic 3D embedder aligned to (garbage, pothole, drainage)."""

    def encode(self, texts, batch_size=32, show_progress_bar=False, convert_to_numpy=True):
        vectors = []
        for text in texts:
            lower = text.lower()
            vectors.append(
                [
                    1.0 if ("garbage" in lower or "waste" in lower) else 0.05,
                    1.0 if ("pothole" in lower or "road" in lower) else 0.05,
                    1.0 if ("drain" in lower or "waterlog" in lower) else 0.05,
                ]
            )
        return np.asarray(vectors, dtype=np.float32)


def _create_temp_index(tmp_dir: Path) -> tuple[Path, Path]:
    proc_dir = tmp_dir / "processed"
    vec_dir = tmp_dir / "vector_store"
    proc_dir.mkdir()
    index_path = vec_dir / "test.index"
    meta_path = vec_dir / "test_meta.json"

    chunk_texts = [
        "Garbage accumulation and solid waste collection guidelines.",
        "Pothole patching and road damage repair timelines.",
        "Stormwater drainage maintenance and clearing blocked drains.",
    ]
    chunks = [
        DocumentChunk(
            chunk_id=i + 1,
            text=t,
            start_char=0,
            end_char=len(t),
            char_count=len(t),
        )
        for i, t in enumerate(chunk_texts)
    ]
    doc = ProcessedDocument(
        document_id="doc_test",
        filename="municipal_rules.pdf",
        page_count=1,
        char_count=sum(len(t) for t in chunk_texts),
        chunk_count=len(chunks),
        chunk_size=1000,
        chunk_overlap=200,
        processed_at="2026-12-28 00:00:00 UTC",
        status="Processed",
        cleaned_text="\n".join(chunk_texts),
        chunks=chunks,
    )
    (proc_dir / "doc_test.json").write_text(doc.model_dump_json(indent=2), encoding="utf-8")

    build_vector_store(
        processed_dir=proc_dir,
        index_path=index_path,
        metadata_path=meta_path,
        model_name="keyword-fake",
        embedding_model=_KeywordEmbeddingModel(),
    )
    return index_path, meta_path


class TestRetriever(unittest.TestCase):
    def test_retrieve_returns_most_relevant_chunks_ranked(self):
        with tempfile.TemporaryDirectory() as tmp:
            index_path, meta_path = _create_temp_index(Path(tmp))
            results = retrieve_relevant_chunks(
                "overflowing garbage accumulation on street",
                top_k=5,
                index_path=index_path,
                metadata_path=meta_path,
                embedding_model=_KeywordEmbeddingModel(),
            )

            self.assertEqual(len(results), 3)
            self.assertIsInstance(results[0], RetrievedChunk)
            self.assertEqual(results[0].rank, 1)
            self.assertEqual(results[0].filename, "municipal_rules.pdf")
            self.assertEqual(results[0].chunk_id, 1)
            self.assertIn("Garbage", results[0].text)
            self.assertGreaterEqual(results[0].score, results[1].score)

    def test_empty_query_raises_retrieval_error(self):
        with self.assertRaises(RetrievalError):
            retrieve_relevant_chunks("   ", embedding_model=_KeywordEmbeddingModel())

    def test_invalid_top_k_raises_retrieval_error(self):
        with self.assertRaises(RetrievalError):
            retrieve_relevant_chunks("pothole", top_k=0, embedding_model=_KeywordEmbeddingModel())

    def test_missing_index_files_raise_retrieval_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RetrievalError):
                retrieve_relevant_chunks(
                    "drainage problem",
                    index_path=Path(tmp) / "missing.index",
                    metadata_path=Path(tmp) / "missing.json",
                    embedding_model=_KeywordEmbeddingModel(),
                )

    def test_build_rag_query_combines_category_description_and_observations(self):
        query = build_rag_query(
            issue_category="garbage accumulation",
            user_description="Overflowing waste near market entrance",
            observations=["Piles of plastic and food waste", "Blocked pavement"],
        )
        self.assertIn("garbage accumulation", query)
        self.assertIn("Overflowing waste near market entrance", query)
        self.assertIn("Piles of plastic and food waste", query)

        custom_query = build_rag_query(
            issue_category="other",
            custom_issue_label="Broken Bus Shelter",
            user_description="Damaged roof at main junction",
        )
        self.assertIn("Broken Bus Shelter", custom_query)
        self.assertIn("Damaged roof at main junction", custom_query)

    def test_min_score_filters_out_weak_matches(self):
        with tempfile.TemporaryDirectory() as tmp:
            index_path, meta_path = _create_temp_index(Path(tmp))
            results = retrieve_relevant_chunks(
                "overflowing garbage accumulation on street",
                top_k=5,
                min_score=0.90,
                index_path=index_path,
                metadata_path=meta_path,
                embedding_model=_KeywordEmbeddingModel(),
            )
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0].chunk_id, 1)

            none_match = retrieve_relevant_chunks(
                "overflowing garbage accumulation on street",
                top_k=5,
                min_score=1.01,
                index_path=index_path,
                metadata_path=meta_path,
                embedding_model=_KeywordEmbeddingModel(),
            )
            self.assertEqual(none_match, [])


if __name__ == "__main__":
    unittest.main()
