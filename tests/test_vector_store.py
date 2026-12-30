"""Unit tests for the Phase 4 FAISS vector store module.

Uses a deterministic fake embedding model so tests run fast and offline without
downloading Hugging Face weights.
"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.rag.document_processor import DocumentChunk, ProcessedDocument
from src.rag.vector_store import (
    NoDocumentsToIndexError,
    build_vector_store,
    collect_chunk_records,
    load_vector_store,
)


class _FakeEmbeddingModel:
    def __init__(self, dim: int = 8):
        self.dim = dim

    def encode(self, texts, batch_size=32, show_progress_bar=False, convert_to_numpy=True):
        rng = np.random.default_rng(42)
        return rng.normal(size=(len(texts), self.dim)).astype(np.float32)


def _write_sample_doc(processed_dir: Path, doc_id: str, filename: str, texts: list[str]) -> None:
    chunks = [
        DocumentChunk(
            chunk_id=i + 1,
            text=t,
            start_char=0,
            end_char=len(t),
            char_count=len(t),
        )
        for i, t in enumerate(texts)
    ]
    doc = ProcessedDocument(
        document_id=doc_id,
        filename=filename,
        page_count=1,
        char_count=sum(len(t) for t in texts),
        chunk_count=len(chunks),
        chunk_size=1000,
        chunk_overlap=200,
        processed_at="2026-12-28 00:00:00 UTC",
        status="Processed",
        cleaned_text="\n".join(texts),
        chunks=chunks,
    )
    (processed_dir / f"{doc_id}.json").write_text(doc.model_dump_json(indent=2), encoding="utf-8")


class TestVectorStore(unittest.TestCase):
    def test_collect_chunk_records_preserves_metadata_and_dedupes(self):
        doc = ProcessedDocument(
            document_id="doc_1",
            filename="guide.pdf",
            page_count=1,
            char_count=20,
            chunk_count=3,
            chunk_size=100,
            chunk_overlap=20,
            processed_at="2026-12-28 00:00:00 UTC",
            cleaned_text="hello world",
            chunks=[
                DocumentChunk(chunk_id=1, text="First chunk", start_char=0, end_char=11, char_count=11),
                DocumentChunk(chunk_id=1, text="Duplicate ID", start_char=0, end_char=12, char_count=12),
                DocumentChunk(chunk_id=2, text="   ", start_char=0, end_char=3, char_count=3),
            ],
        )
        texts, records = collect_chunk_records([doc])
        self.assertEqual(len(texts), 1)
        self.assertEqual(len(records), 1)
        self.assertEqual(
            set(records[0].keys()),
            {"document_id", "filename", "chunk_id", "text"},
        )
        self.assertEqual(records[0]["document_id"], "doc_1")
        self.assertEqual(records[0]["filename"], "guide.pdf")
        self.assertEqual(records[0]["chunk_id"], 1)
        self.assertEqual(records[0]["text"], "First chunk")

    def test_build_and_load_vector_store_without_duplicates_on_rebuild(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc_dir = Path(tmp) / "processed"
            vec_dir = Path(tmp) / "vector_store"
            proc_dir.mkdir()
            index_path = vec_dir / "test.index"
            meta_path = vec_dir / "test_meta.json"

            _write_sample_doc(
                proc_dir,
                "doc_a",
                "roads.pdf",
                ["Pothole repair guideline one.", "Drainage clearance guideline two."],
            )
            fake_model = _FakeEmbeddingModel(dim=16)

            first = build_vector_store(
                processed_dir=proc_dir,
                index_path=index_path,
                metadata_path=meta_path,
                model_name="fake-model",
                embedding_model=fake_model,
            )
            self.assertEqual(first.num_chunks, 2)
            self.assertEqual(first.embedding_dimension, 16)
            self.assertTrue(index_path.exists())
            self.assertTrue(meta_path.exists())

            # Rebuilding must overwrite cleanly with zero duplicate vectors
            second = build_vector_store(
                processed_dir=proc_dir,
                index_path=index_path,
                metadata_path=meta_path,
                model_name="fake-model",
                embedding_model=fake_model,
            )
            self.assertEqual(second.num_chunks, 2)

            index, metadata = load_vector_store(
                index_path=index_path,
                metadata_path=meta_path,
            )
            self.assertEqual(index.ntotal, 2)
            self.assertEqual(len(metadata["chunks"]), 2)
            self.assertEqual(metadata["chunks"][0]["chunk_id"], 1)
            self.assertEqual(metadata["chunks"][1]["chunk_id"], 2)

    def test_missing_or_empty_documents_raise_clean_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty_dir = Path(tmp) / "empty"
            empty_dir.mkdir()
            with self.assertRaises(NoDocumentsToIndexError):
                build_vector_store(
                    processed_dir=empty_dir,
                    index_path=Path(tmp) / "x.index",
                    metadata_path=Path(tmp) / "x.json",
                    embedding_model=_FakeEmbeddingModel(),
                )

    def test_corrupted_json_is_skipped_gracefully(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc_dir = Path(tmp) / "processed"
            proc_dir.mkdir()
            (proc_dir / "broken.json").write_text("{not valid json", encoding="utf-8")
            _write_sample_doc(proc_dir, "doc_ok", "valid.pdf", ["Valid municipal text."])

            result = build_vector_store(
                processed_dir=proc_dir,
                index_path=Path(tmp) / "ok.index",
                metadata_path=Path(tmp) / "ok.json",
                embedding_model=_FakeEmbeddingModel(dim=8),
            )
            self.assertEqual(result.num_chunks, 1)


if __name__ == "__main__":
    unittest.main()
