"""Professional PDF complaint report exporter for CivicSight AI (Phase 6).

Uses PyMuPDF (`fitz`) — already installed in the project — to render a clean,
multi-page municipal complaint PDF with CivicSight AI branding, structured
details, embedded photographic evidence, AI findings, recommended corrective
actions, municipal guideline references, and honest disclaimers.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Optional, Sequence, Union

import fitz  # PyMuPDF
from PIL import Image

from src.reports.models import StructuredComplaint
from src.vision.analyzer import open_and_normalize_image

PAGE_WIDTH = 595.0   # A4 portrait (pt)
PAGE_HEIGHT = 842.0
MARGIN_X = 44.0
MARGIN_TOP = 42.0
MARGIN_BOTTOM = 46.0
CONTENT_WIDTH = PAGE_WIDTH - 2 * MARGIN_X

# CivicSight AI cohesive dark-navy & slate palette
NAVY = (0.06, 0.14, 0.28)
ACCENT = (0.12, 0.45, 0.72)
SLATE = (0.28, 0.33, 0.41)
LIGHT_BG = (0.94, 0.96, 0.98)
BORDER = (0.80, 0.84, 0.90)
TEXT_DARK = (0.10, 0.12, 0.16)
TEXT_MUTED = (0.40, 0.45, 0.52)


def _pdf_safe(text: str) -> str:
    """Replace Unicode punctuation that base Helvetica (`helv`) renders as `?`."""
    return (
        (text or "")
        .replace("•", "-")
        .replace("–", "-")
        .replace("—", "-")
        .replace("’", "'")
        .replace("‘", "'")
        .replace("“", '"')
        .replace("”", '"')
    )


class _PDFWriter:
    """Small cursor-based helper for laying out clean A4 pages with PyMuPDF."""

    def __init__(self) -> None:
        self.doc = fitz.open()
        self.page: fitz.Page = self.doc.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT)
        self.y = MARGIN_TOP

    def ensure_space(self, height: float) -> None:
        if self.y + height > PAGE_HEIGHT - MARGIN_BOTTOM:
            self.page = self.doc.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT)
            self.y = MARGIN_TOP

    def draw_banner(self, title: str, subtitle: str, ref_id: str, generated_at: str) -> None:
        banner_rect = fitz.Rect(0, 0, PAGE_WIDTH, 92)
        self.page.draw_rect(banner_rect, color=NAVY, fill=NAVY)
        self.page.insert_text((MARGIN_X, 34), title, fontsize=18, fontname="helv", color=(1, 1, 1))
        self.page.insert_text((MARGIN_X, 54), subtitle, fontsize=10, fontname="helv", color=(0.82, 0.88, 0.95))
        meta_line = f"Reference: {ref_id or 'DRAFT'}   |   Generated: {generated_at}"
        self.page.insert_text((MARGIN_X, 74), meta_line, fontsize=8.5, fontname="helv", color=(0.72, 0.80, 0.90))
        self.y = 112

    def draw_section_title(self, text: str) -> None:
        self.ensure_space(28)
        self.page.draw_rect(
            fitz.Rect(MARGIN_X, self.y, MARGIN_X + 4, self.y + 16),
            color=ACCENT,
            fill=ACCENT,
        )
        self.page.insert_text(
            (MARGIN_X + 10, self.y + 13),
            text,
            fontsize=11.5,
            fontname="helv",
            color=NAVY,
        )
        self.y += 23

    def draw_kv_table(self, rows: Sequence[tuple[str, str]]) -> None:
        label_w = 132.0
        val_w = CONTENT_WIDTH - label_w
        for label, value in rows:
            val_text = _pdf_safe(value.strip() or "N/A")
            # Estimate height generously so insert_textbox never clips a single line
            lines = max(1, (len(val_text) // 58) + val_text.count("\n") + 1)
            row_h = max(24.0, lines * 15.0 + 10.0)
            self.ensure_space(row_h + 2)
            row_rect = fitz.Rect(MARGIN_X, self.y, MARGIN_X + CONTENT_WIDTH, self.y + row_h)
            self.page.draw_rect(row_rect, color=BORDER, fill=LIGHT_BG, width=0.5)
            self.page.insert_text(
                (MARGIN_X + 6, self.y + 15),
                _pdf_safe(label),
                fontsize=8.5,
                fontname="helv",
                color=SLATE,
            )
            self.page.insert_textbox(
                fitz.Rect(MARGIN_X + label_w, self.y + 4, MARGIN_X + CONTENT_WIDTH - 6, self.y + row_h - 2),
                val_text,
                fontsize=9,
                fontname="helv",
                color=TEXT_DARK,
            )
            self.y += row_h
        self.y += 10

    def draw_paragraph(self, text: str, *, fontsize: float = 9.2, color=TEXT_DARK) -> None:
        cleaned = _pdf_safe((text or "").strip() or "None provided.")
        est_lines = max(1, (len(cleaned) // 88) + cleaned.count("\n") + 1)
        needed = min(220.0, est_lines * (fontsize * 1.45) + 12.0)
        self.ensure_space(needed)

        rect = fitz.Rect(MARGIN_X, self.y, MARGIN_X + CONTENT_WIDTH, PAGE_HEIGHT - MARGIN_BOTTOM)
        remaining = self.page.insert_textbox(
            rect,
            cleaned,
            fontsize=fontsize,
            fontname="helv",
            color=color,
        )
        # If text filled too much space and returned negative, add a clean fallback page
        if remaining < 0:
            self.page = self.doc.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT)
            self.y = MARGIN_TOP
            rect = fitz.Rect(MARGIN_X, self.y, MARGIN_X + CONTENT_WIDTH, PAGE_HEIGHT - MARGIN_BOTTOM)
            self.page.insert_textbox(rect, cleaned, fontsize=fontsize, fontname="helv", color=color)
            self.y += min(PAGE_HEIGHT - MARGIN_TOP - MARGIN_BOTTOM - 20, est_lines * fontsize * 1.38 + 10)
        else:
            used_h = (PAGE_HEIGHT - MARGIN_BOTTOM - self.y) - remaining
            self.y += max(16.0, used_h + 8.0)

    def draw_bullets(self, items: Sequence[str], empty_text: str) -> None:
        cleaned = [i.strip() for i in items if i and i.strip()]
        if not cleaned:
            self.draw_paragraph(empty_text, fontsize=8.8, color=TEXT_MUTED)
            return
        for item in cleaned:
            self.draw_paragraph(f"- {item}", fontsize=9.0, color=TEXT_DARK)

    def draw_evidence_image(
        self,
        image_bytes: Optional[bytes],
        caption: str = "",
    ) -> None:
        if not image_bytes:
            self.draw_paragraph("No photograph was attached to this complaint.", fontsize=8.8, color=TEXT_MUTED)
            return

        try:
            rgb, _ = open_and_normalize_image(image_bytes)
            if rgb.mode != "RGB":
                rgb = rgb.convert("RGB")
            w_px, h_px = rgb.size
            png_buf = io.BytesIO()
            rgb.save(png_buf, format="PNG")
            png_bytes = png_buf.getvalue()
        except Exception:
            self.draw_paragraph("Attached photograph could not be embedded in the PDF.", fontsize=8.8, color=TEXT_MUTED)
            return

        max_w = CONTENT_WIDTH
        max_h = 220.0
        scale = min(max_w / max(1, w_px), max_h / max(1, h_px))
        draw_w = w_px * scale
        draw_h = h_px * scale

        self.ensure_space(draw_h + 26.0)
        x0 = MARGIN_X + (CONTENT_WIDTH - draw_w) / 2.0
        img_rect = fitz.Rect(x0, self.y, x0 + draw_w, self.y + draw_h)
        self.page.draw_rect(img_rect, color=BORDER, width=0.75)
        self.page.insert_image(img_rect, stream=png_bytes)
        self.y += draw_h + 6.0
        if caption:
            self.page.insert_text(
                (MARGIN_X, self.y + 8),
                caption,
                fontsize=8.2,
                fontname="helv",
                color=TEXT_MUTED,
            )
            self.y += 16.0
        self.y += 6.0

    def add_footers(self) -> None:
        total_pages = len(self.doc)
        for idx, page in enumerate(self.doc, start=1):
            y_line = PAGE_HEIGHT - 28
            page.draw_line((MARGIN_X, y_line - 6), (PAGE_WIDTH - MARGIN_X, y_line - 6), color=BORDER, width=0.5)
            page.insert_text(
                (MARGIN_X, y_line + 6),
                "Generated by CivicSight AI - Citizen-assisted civic issue evidence report",
                fontsize=7.5,
                fontname="helv",
                color=TEXT_MUTED,
            )
            page.insert_text(
                (PAGE_WIDTH - MARGIN_X - 54, y_line + 6),
                f"Page {idx} of {total_pages}",
                fontsize=7.5,
                fontname="helv",
                color=TEXT_MUTED,
            )

    def to_bytes(self) -> bytes:
        self.add_footers()
        pdf_bytes = self.doc.tobytes()
        self.doc.close()
        return pdf_bytes


def generate_complaint_pdf(
    complaint: StructuredComplaint,
    *,
    report_code: str = "",
    status: str = "Submitted",
    image_bytes: Optional[bytes] = None,
    image_path: Optional[Union[str, Path]] = None,
) -> bytes:
    """Render a professional municipal complaint report as PDF bytes."""
    evidence_bytes = image_bytes
    if evidence_bytes is None and image_path:
        path_obj = Path(image_path)
        if path_obj.exists():
            evidence_bytes = path_obj.read_bytes()

    ref_id = report_code or complaint.complaint_id or "DRAFT"
    writer = _PDFWriter()

    writer.draw_banner(
        title="CivicSight AI",
        subtitle="Structured Municipal Civic Issue Complaint Report",
        ref_id=ref_id,
        generated_at=complaint.generated_at,
    )

    writer.draw_section_title("1. Complaint Details")
    writer.draw_kv_table(
        [
            ("Complaint ID", ref_id),
            ("Status", status),
            ("To (Department)", complaint.department),
            ("Complaint Title", complaint.subject),
            ("Issue Category", complaint.issue_category),
            ("Severity Level", f"{complaint.estimated_severity} (visual estimate)"),
            ("Location (User-Selected)", complaint.location_summary),
            ("Date & Time", complaint.generated_at),
        ]
    )

    writer.draw_section_title("2. Citizen-Provided Description")
    writer.draw_paragraph(complaint.user_description)

    writer.draw_section_title("3. Photographic Evidence")
    caption = (
        f"Attached Image: {complaint.evidence_image_filename}"
        if complaint.evidence_image_filename
        else "Attached citizen-submitted photograph"
    )
    writer.draw_evidence_image(evidence_bytes, caption=caption)

    writer.draw_section_title("4. AI Visual Observations & Findings")
    writer.draw_bullets(
        complaint.visual_observations,
        "No specific visual observations were recorded.",
    )
    if complaint.ai_findings:
        writer.y += 4
        writer.draw_paragraph("AI-Generated Multimodal Findings:", fontsize=9.0, color=NAVY)
        writer.draw_bullets(complaint.ai_findings, "")

    writer.draw_section_title("5. Potential Public Safety Concerns")
    writer.draw_bullets(
        complaint.safety_concerns,
        "No specific safety concerns were recorded.",
    )

    writer.draw_section_title("6. Recommended Corrective Actions")
    writer.draw_paragraph(complaint.recommended_action)

    writer.draw_section_title("7. Municipal Guideline References")
    if complaint.guideline_references:
        for ref in complaint.guideline_references:
            src = ref.get("filename", "Unknown PDF")
            chunk_id = ref.get("chunk_id", "N/A")
            page_num = ref.get("page_number")
            score = ref.get("score")
            page_str = f" | Page: {page_num}" if page_num else ""
            score_str = f" | Score: {float(score):.4f}" if isinstance(score, (int, float)) else ""
            writer.draw_paragraph(
                f"Source: {src} | Chunk ID: {chunk_id}{page_str}{score_str}",
                fontsize=8.6,
                color=ACCENT,
            )
            excerpt = str(ref.get("excerpt", "")).strip()
            if excerpt:
                snippet = excerpt[:420] + ("..." if len(excerpt) > 420 else "")
                writer.draw_paragraph(snippet, fontsize=8.5, color=TEXT_DARK)
    else:
        writer.draw_paragraph(
            complaint.guidelines_note
            or "No strongly matching municipal guideline was found in the indexed documents.",
            fontsize=8.8,
            color=TEXT_MUTED,
        )

    writer.draw_section_title("8. Limitations & Disclaimers")
    writer.draw_bullets(
        complaint.limitations_and_disclaimers,
        "No additional disclaimers recorded.",
    )

    return writer.to_bytes()
