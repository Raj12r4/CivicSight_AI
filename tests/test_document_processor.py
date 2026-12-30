"""Unit tests for the municipal PDF document processor (PyMuPDF)."""

import tempfile
import unittest
from pathlib import Path

import fitz  # PyMuPDF

from src.rag import (
    EmptyDocumentError,
    InvalidPDFError,
    chunk_text,
    clean_text,
    extract_text_from_pdf,
    extract_text_with_metadata,
    list_processed_documents,
    process_and_save_pdf,
)


def _create_sample_pdf(pages: list[str]) -> bytes:
    """Generate an in-memory PDF with the given page texts using PyMuPDF."""
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_textbox(fitz.Rect(50, 50, 560, 790), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


class TestTextCleaningAndChunking(unittest.TestCase):
    def test_clean_text_removes_extra_whitespace_and_invisible_chars(self):
        raw = "  Pothole\u00ad   Repair\u200b\tGuidelines  \r\n\r\n   \nSection   1:   Timeline\x07\n"
        cleaned = clean_text(raw)
        self.assertEqual(cleaned, "Pothole Repair Guidelines\nSection 1: Timeline")

    def test_chunk_text_creates_overlapping_chunks(self):
        text = " ".join([f"word{i}" for i in range(120)])
        chunks = chunk_text(text, chunk_size=150, chunk_overlap=40)
        self.assertGreater(len(chunks), 2)
        self.assertEqual(chunks[0].chunk_id, 1)
        self.assertTrue(all(len(c.text) <= 150 for c in chunks))
        # Ensure consecutive chunks overlap on character ranges
        self.assertLess(chunks[1].start_char, chunks[0].end_char)

    def test_chunk_text_validates_parameters(self):
        with self.assertRaises(ValueError):
            chunk_text("Some text", chunk_size=0, chunk_overlap=0)
        with self.assertRaises(ValueError):
            chunk_text("Some text", chunk_size=100, chunk_overlap=100)


class TestPDFExtractionAndStorage(unittest.TestCase):
    def test_extract_text_from_valid_multipage_pdf(self):
        pdf_bytes = _create_sample_pdf(
            [
                "Municipal Road Maintenance Manual. Potholes must be repaired promptly.",
                "Sanitation Rule 4: Garbage accumulation must be cleared within 24 hours.",
            ]
        )
        raw_text, page_count = extract_text_from_pdf(pdf_bytes)
        self.assertEqual(page_count, 2)
        self.assertIn("Potholes", raw_text)
        self.assertIn("Garbage accumulation", raw_text)

    def test_invalid_pdf_raises_error(self):
        with self.assertRaises(InvalidPDFError):
            extract_text_from_pdf(b"this is definitely not a PDF file")

    def test_empty_bytes_raises_invalid_pdf(self):
        with self.assertRaises(InvalidPDFError):
            extract_text_from_pdf(b"")

    def test_blank_pdf_raises_empty_document_error(self):
        blank_pdf = _create_sample_pdf([""])
        with self.assertRaises(EmptyDocumentError):
            extract_text_from_pdf(blank_pdf)

    def test_process_and_save_pdf_persists_pdf_and_json_metadata(self):
        pdf_bytes = _create_sample_pdf(
            [
                "Street Lighting Maintenance Standards.\n"
                + ("Regular inspection keeps public roads safe at night. " * 20),
                "Complaint Escalation Procedure.\n"
                + ("High severity civic hazards require priority dispatch. " * 15),
            ]
        )

        with tempfile.TemporaryDirectory() as tmp:
            docs_dir = Path(tmp) / "documents"
            processed_dir = Path(tmp) / "processed"

            result = process_and_save_pdf(
                pdf_bytes=pdf_bytes,
                filename="Municipal Guidelines 2026.pdf",
                chunk_size=400,
                chunk_overlap=80,
                documents_dir=docs_dir,
                processed_dir=processed_dir,
            )

            self.assertEqual(result.filename, "Municipal_Guidelines_2026.pdf")
            self.assertEqual(result.page_count, 2)
            self.assertGreater(result.chunk_count, 1)
            self.assertEqual(result.status, "Processed")
            self.assertTrue(Path(result.saved_pdf_path).exists())
            self.assertTrue(Path(result.saved_json_path).exists())

            loaded = list_processed_documents(processed_dir)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].document_id, result.document_id)
            self.assertEqual(loaded[0].chunk_count, result.chunk_count)

    def test_ocr_fallback_runs_only_on_scanned_blank_pages(self):
        pdf_bytes = _create_sample_pdf(
            [
                "Selectable text on page 1.",
                "",  # Simulated scanned page with no embedded text
            ]
        )
        ocr_calls = []

        def fake_ocr(page):
            ocr_calls.append(page.number + 1)
            return "Scanned pothole repair guidelines recovered via OCR."

        raw_text, page_count, ocr_pages = extract_text_with_metadata(
            pdf_bytes,
            enable_ocr=True,
            ocr_fn=fake_ocr,
        )
        self.assertEqual(page_count, 2)
        self.assertEqual(ocr_pages, 1)
        self.assertEqual(ocr_calls, [2])
        self.assertIn("Selectable text on page 1.", raw_text)
        self.assertIn("recovered via OCR", raw_text)

    def test_ocr_disabled_skips_scanned_pages(self):
        blank_pdf = _create_sample_pdf([""])
        with self.assertRaises(EmptyDocumentError):
            extract_text_with_metadata(
                blank_pdf,
                enable_ocr=False,
                ocr_fn=lambda _: "Should not be called",
            )


if __name__ == "__main__":
    unittest.main()
