"""Municipal PDF document processing module for CivicSight AI.

Uses PyMuPDF (`fitz`) to extract text from municipal guidelines and regulations,
cleans formatting artifacts, splits text into overlapping chunks, and persists
the processed text and metadata as JSON inside `data/processed/`.

Embeddings and vector database storage (Sentence Transformers / FAISS) are
intentionally deferred to Phase 4.
"""

from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional, Tuple, Union

import fitz  # PyMuPDF
from pydantic import BaseModel, Field

from app.config import DOCUMENTS_DIR, PROCESSED_DOCS_DIR

DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 150

# Characters to strip: soft hyphens, zero-width chars, BOM, and stray control chars
_INVISIBLE_CHARS_RE = re.compile(r"[\u00ad\u200b\u200c\u200d\ufeff\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


class DocumentProcessingError(Exception):
    """Base exception for PDF ingestion and processing errors."""


class InvalidPDFError(DocumentProcessingError):
    """Raised when the uploaded file is not a valid, readable PDF."""


class EmptyDocumentError(DocumentProcessingError):
    """Raised when a PDF contains no extractable text."""


class DocumentChunk(BaseModel):
    """A single overlapping text chunk extracted from a municipal PDF."""

    chunk_id: int
    text: str
    start_char: int
    end_char: int
    char_count: int


class ProcessedDocument(BaseModel):
    """Metadata, cleaned text, and chunks saved after processing a PDF."""

    document_id: str
    filename: str
    page_count: int
    ocr_pages_used: int = 0
    char_count: int
    chunk_count: int
    chunk_size: int
    chunk_overlap: int
    processed_at: str
    status: str = "Processed"
    cleaned_text: str
    chunks: list[DocumentChunk] = Field(default_factory=list)
    saved_pdf_path: str = ""
    saved_json_path: str = ""


def _sanitize_filename(filename: str) -> str:
    """Make an uploaded filename safe for saving locally."""
    base = Path(filename or "document.pdf").name
    cleaned = _SAFE_NAME_RE.sub("_", base).strip("._")
    if not cleaned:
        cleaned = "document.pdf"
    if not cleaned.lower().endswith(".pdf"):
        cleaned = f"{cleaned}.pdf"
    return cleaned


def clean_text(raw_text: str) -> str:
    """Clean extracted PDF text by removing unwanted characters and excess whitespace."""
    if not raw_text:
        return ""

    # Normalize line endings and drop invisible/control characters.
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\xa0", " ")
    text = _INVISIBLE_CHARS_RE.sub("", text)

    # Collapse spaces per line and drop empty/whitespace-only lines.
    cleaned_lines: list[str] = []
    for line in text.split("\n"):
        normalized = _MULTI_SPACE_RE.sub(" ", line).strip()
        if normalized:
            cleaned_lines.append(normalized)

    text = "\n".join(cleaned_lines)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[DocumentChunk]:
    """Split cleaned text into overlapping chunks preferring natural boundaries."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size.")

    chunks: list[DocumentChunk] = []
    start = 0
    total_len = len(cleaned)
    chunk_id = 1

    while start < total_len:
        end = min(start + chunk_size, total_len)

        # Prefer breaking on a newline or space near the end of the chunk.
        if end < total_len:
            search_start = start + int(chunk_size * 0.6)
            split_at = cleaned.rfind("\n", search_start, end)
            if split_at == -1:
                split_at = cleaned.rfind(" ", search_start, end)
            if split_at > start:
                end = split_at

        chunk_content = cleaned[start:end].strip()
        if chunk_content:
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    text=chunk_content,
                    start_char=start,
                    end_char=end,
                    char_count=len(chunk_content),
                )
            )
            chunk_id += 1

        if end >= total_len:
            break

        next_start = max(end - chunk_overlap, start + 1)
        start = next_start

    return chunks


DEFAULT_OCR_DPI = 200
DEFAULT_OCR_LANGUAGE = "eng"


def is_ocr_available() -> bool:
    """Return True if the system `tesseract` OCR CLI binary is installed."""
    return shutil.which("tesseract") is not None


def ocr_pdf_page(
    page: fitz.Page,
    *,
    dpi: int = DEFAULT_OCR_DPI,
    language: str = DEFAULT_OCR_LANGUAGE,
    timeout: int = 60,
) -> str:
    """Render a PDF page to PNG with PyMuPDF and run Tesseract OCR via CLI."""
    tesseract_bin = shutil.which("tesseract")
    if not tesseract_bin:
        raise DocumentProcessingError(
            "Tesseract OCR is not installed on this system. Install it with "
            "`brew install tesseract` to enable OCR for scanned PDFs."
        )

    pix = page.get_pixmap(dpi=dpi)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        pix.save(str(tmp_path))

        proc = subprocess.run(
            [tesseract_bin, str(tmp_path), "stdout", "-l", language, "--psm", "3"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode != 0:
            raise DocumentProcessingError(
                f"Tesseract OCR failed on page {page.number + 1}."
            )
        return proc.stdout or ""
    except subprocess.TimeoutExpired as exc:
        raise DocumentProcessingError(
            f"OCR timed out on page {page.number + 1}."
        ) from exc
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def extract_text_with_metadata(
    pdf_bytes: bytes,
    *,
    enable_ocr: bool = False,
    ocr_dpi: int = DEFAULT_OCR_DPI,
    ocr_language: str = DEFAULT_OCR_LANGUAGE,
    ocr_fn: Optional[Callable[[fitz.Page], str]] = None,
) -> Tuple[str, int, int]:
    """Extract raw text, page count, and number of OCR-processed pages.

    Normal pages with selectable text use fast PyMuPDF extraction. Only pages
    with no extractable text fall back to Tesseract OCR when `enable_ocr=True`.
    """
    if not pdf_bytes:
        raise InvalidPDFError("The uploaded PDF file is empty (0 bytes).")

    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise InvalidPDFError(
            "The uploaded file could not be opened as a valid PDF. "
            "Please upload an uncorrupted municipal PDF document."
        ) from exc

    ocr_pages_used = 0
    ocr_runner = ocr_fn
    if enable_ocr and ocr_runner is None and is_ocr_available():
        ocr_runner = lambda p: ocr_pdf_page(p, dpi=ocr_dpi, language=ocr_language)

    try:
        if doc.is_encrypted:
            raise InvalidPDFError(
                "This PDF is password-protected. Please upload an unlocked copy."
            )

        page_count = len(doc)
        if page_count == 0:
            raise EmptyDocumentError("The uploaded PDF contains no pages.")

        page_texts: list[str] = []
        for page in doc:
            page_text = page.get_text("text") or ""
            if page_text.strip():
                page_texts.append(page_text)
            elif enable_ocr and ocr_runner is not None:
                ocr_text = ocr_runner(page) or ""
                if ocr_text.strip():
                    page_texts.append(ocr_text)
                    ocr_pages_used += 1

        raw_text = "\n".join(page_texts)
    except (InvalidPDFError, EmptyDocumentError, DocumentProcessingError):
        raise
    except Exception as exc:
        raise DocumentProcessingError(
            "An error occurred while extracting text from the PDF."
        ) from exc
    finally:
        doc.close()

    if not raw_text.strip():
        if enable_ocr and ocr_runner is None:
            raise EmptyDocumentError(
                "No extractable text was found in this PDF, and Tesseract OCR is "
                "not installed (`brew install tesseract`)."
            )
        raise EmptyDocumentError(
            "No extractable text was found in this PDF, even after OCR."
            if enable_ocr
            else (
                "No extractable text was found in this PDF. It may be empty or contain "
                "only scanned images. Enable OCR to process scanned pages."
            )
        )

    return raw_text, page_count, ocr_pages_used


def extract_text_from_pdf(
    pdf_bytes: bytes,
    *,
    enable_ocr: bool = False,
    ocr_dpi: int = DEFAULT_OCR_DPI,
    ocr_language: str = DEFAULT_OCR_LANGUAGE,
    ocr_fn: Optional[Callable[[fitz.Page], str]] = None,
) -> Tuple[str, int]:
    """Extract raw text and page count from PDF bytes using PyMuPDF (and optional OCR)."""
    raw_text, page_count, _ = extract_text_with_metadata(
        pdf_bytes,
        enable_ocr=enable_ocr,
        ocr_dpi=ocr_dpi,
        ocr_language=ocr_language,
        ocr_fn=ocr_fn,
    )
    return raw_text, page_count


def process_and_save_pdf(
    pdf_bytes: bytes,
    filename: str,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    enable_ocr: bool = False,
    ocr_dpi: int = DEFAULT_OCR_DPI,
    ocr_language: str = DEFAULT_OCR_LANGUAGE,
    ocr_fn: Optional[Callable[[fitz.Page], str]] = None,
    documents_dir: Optional[Union[str, Path]] = None,
    processed_dir: Optional[Union[str, Path]] = None,
) -> ProcessedDocument:
    """Extract, clean, chunk, and persist a municipal PDF and its JSON metadata."""
    safe_name = _sanitize_filename(filename)
    raw_text, page_count, ocr_pages_used = extract_text_with_metadata(
        pdf_bytes,
        enable_ocr=enable_ocr,
        ocr_dpi=ocr_dpi,
        ocr_language=ocr_language,
        ocr_fn=ocr_fn,
    )
    cleaned = clean_text(raw_text)
    if not cleaned:
        raise EmptyDocumentError(
            "The PDF contained no readable text after cleaning."
        )

    chunks = chunk_text(cleaned, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    digest = hashlib.sha256(pdf_bytes).hexdigest()[:10]
    stem = Path(safe_name).stem
    doc_id = f"{stem}_{digest}"

    target_docs_dir = Path(documents_dir) if documents_dir else Path(DOCUMENTS_DIR)
    target_processed_dir = Path(processed_dir) if processed_dir else Path(PROCESSED_DOCS_DIR)
    target_docs_dir.mkdir(parents=True, exist_ok=True)
    target_processed_dir.mkdir(parents=True, exist_ok=True)

    pdf_path = target_docs_dir / safe_name
    pdf_path.write_bytes(pdf_bytes)

    json_path = target_processed_dir / f"{doc_id}.json"
    processed = ProcessedDocument(
        document_id=doc_id,
        filename=safe_name,
        page_count=page_count,
        ocr_pages_used=ocr_pages_used,
        char_count=len(cleaned),
        chunk_count=len(chunks),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        processed_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        status="Processed",
        cleaned_text=cleaned,
        chunks=chunks,
        saved_pdf_path=str(pdf_path),
        saved_json_path=str(json_path),
    )
    json_path.write_text(processed.model_dump_json(indent=2), encoding="utf-8")
    return processed


def list_processed_documents(
    processed_dir: Optional[Union[str, Path]] = None,
) -> list[ProcessedDocument]:
    """Load all previously processed municipal document records from disk."""
    target_dir = Path(processed_dir) if processed_dir else Path(PROCESSED_DOCS_DIR)
    if not target_dir.exists():
        return []

    documents: list[ProcessedDocument] = []
    for json_file in sorted(
        target_dir.glob("*.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    ):
        try:
            doc = ProcessedDocument.model_validate_json(
                json_file.read_text(encoding="utf-8")
            )
            documents.append(doc)
        except Exception:
            continue
    return documents
