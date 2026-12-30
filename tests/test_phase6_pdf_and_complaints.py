"""Unit & integration tests for Phase 6 Automated Complaint Report Generation."""

import io
import tempfile
import unittest
from pathlib import Path

import fitz
from PIL import Image

from src.multimodal import MultimodalAnalysisResult, MunicipalGuidelineEvidence
from src.reports import (
    LocationDetails,
    ReportStore,
    compute_image_hash,
    format_complaint_text,
    generate_complaint_pdf,
    generate_structured_complaint,
    save_evidence_image,
    validate_complaint_consistency,
)
from src.vision import CivicIssueAnalysis


def _make_png_bytes(color="red", size=(120, 80)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return buf.getvalue()


def _sample_multimodal(
    category="garbage accumulation",
    severity="High",
    with_guidelines=True,
) -> MultimodalAnalysisResult:
    vision = CivicIssueAnalysis(
        issue_category=category,
        visible_observations=["Large waste pile blocking pedestrian footpath"],
        estimated_issue_count=1,
        estimated_severity=severity,
        safety_concerns=["Hygiene hazard and pedestrian obstruction"],
        limitations_and_uncertainty=["Exact volume cannot be measured from a single photo"],
    )
    guidelines = (
        [
            MunicipalGuidelineEvidence(
                rank=1,
                filename="Municipal_Guideline_.pdf",
                document_id="doc_swm",
                chunk_id=330,
                score=0.6142,
                excerpt="Open waste storage areas must prevent leachate runoff and be cleared promptly.",
            )
        ]
        if with_guidelines
        else []
    )
    return MultimodalAnalysisResult(
        detected_issue_category=category,
        estimated_severity=severity,
        image_analysis_summary=f"Detected {category} ({severity} visual estimate).",
        citizen_complaint_summary="Overflowing waste near market entrance for 3 days.",
        visual_evidence=vision.visible_observations,
        safety_concerns=vision.safety_concerns,
        limitations_and_uncertainty=vision.limitations_and_uncertainty,
        municipal_guidelines=guidelines,
        guidelines_status="retrieved" if with_guidelines else "no_strong_match",
        guidelines_note=(
            "Retrieved 1 supporting municipal guideline excerpt."
            if with_guidelines
            else "No strongly matching municipal guideline found."
        ),
        agreement_status="Match",
        consistency_explanation="Visual evidence aligns with the citizen report.",
        contradictions_or_inconsistencies=[],
        consolidated_understanding="Garbage accumulation verified visually and consistent with citizen report.",
        missing_information=["Exact time of last sanitation pickup"],
        confidence_score=0.87,
        vision_analysis=vision,
    )


class TestPhase6ComplaintAndPDF(unittest.TestCase):
    def test_complaint_includes_phase5_findings_and_guidelines(self):
        mm = _sample_multimodal("garbage accumulation", "High", with_guidelines=True)
        loc = LocationDetails(latitude=19.07609, longitude=72.877426, address="MG Road Market")
        comp = generate_structured_complaint(
            analysis=mm.vision_analysis,
            location=loc,
            user_description="Overflowing waste for 3 days",
            multimodal_result=mm,
            image_filename="garbage.png",
        )

        self.assertTrue(comp.complaint_id.startswith("CMP-"))
        self.assertEqual(comp.evidence_image_filename, "garbage.png")
        self.assertTrue(any("Multimodal Understanding" in f for f in comp.ai_findings))
        self.assertTrue(any("87%" in f for f in comp.ai_findings))
        self.assertEqual(len(comp.guideline_references), 1)
        self.assertEqual(comp.guideline_references[0]["filename"], "Municipal_Guideline_.pdf")
        self.assertEqual(comp.guideline_references[0]["chunk_id"], 330)

    def test_complaint_without_guidelines_does_not_invent_rules(self):
        mm = _sample_multimodal("pothole", "Medium", with_guidelines=False)
        loc = LocationDetails(latitude=19.1, longitude=72.9, address="Station Road")
        comp = generate_structured_complaint(
            analysis=mm.vision_analysis,
            location=loc,
            user_description="Pothole near crossing",
            multimodal_result=mm,
        )
        self.assertEqual(comp.guideline_references, [])
        self.assertIn("No strongly matching municipal guideline found", comp.guidelines_note)

    def test_pdf_export_valid_with_branding_image_and_references(self):
        mm = _sample_multimodal("blocked drainage", "High", with_guidelines=True)
        loc = LocationDetails(latitude=19.08, longitude=72.88, address="Sector 9 Drain")
        comp = generate_structured_complaint(
            analysis=mm.vision_analysis,
            location=loc,
            user_description="Blocked drain causing waterlogging",
            multimodal_result=mm,
            image_filename="drain.png",
        )
        pdf_bytes = generate_complaint_pdf(
            comp,
            report_code="CS-20261229-TEST01",
            status="Submitted",
            image_bytes=_make_png_bytes("navy"),
        )

        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
        with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
            self.assertGreaterEqual(len(doc), 1)
            full_text = "\n".join(page.get_text("text") for page in doc)
            images_count = sum(len(page.get_images()) for page in doc)

        self.assertIn("CivicSight AI", full_text)
        self.assertIn("CS-20261229-TEST01", full_text)
        self.assertIn("Municipal_Guideline_.pdf", full_text)
        self.assertIn("Stormwater Drainage", full_text)
        self.assertGreaterEqual(images_count, 1)

    def test_save_evidence_and_history_with_duplicate_prevention(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "reports.db"
            evidence_dir = Path(tmp) / "evidence"
            store = ReportStore(db_path)

            mm = _sample_multimodal("water leakage", "High", with_guidelines=False)
            loc = LocationDetails(latitude=19.076, longitude=72.877, address="Main Pipeline Rd")
            comp = generate_structured_complaint(
                mm.vision_analysis, loc, "Major pipe leak", multimodal_result=mm, image_filename="leak.png"
            )
            img_bytes = _make_png_bytes("blue")
            saved_path = save_evidence_image(img_bytes, "leak.png", comp.complaint_id, evidence_dir=evidence_dir)
            self.assertTrue(Path(saved_path).exists())

            first = store.create_report(
                mm.vision_analysis,
                loc,
                comp,
                image_filename="leak.png",
                image_hash=compute_image_hash(img_bytes),
                evidence_image_path=saved_path,
                user_description="Major pipe leak",
                submission_id="phase6-sub-1",
            )
            duplicate = store.create_report(
                mm.vision_analysis,
                loc,
                comp,
                image_filename="leak.png",
                image_hash=compute_image_hash(img_bytes),
                evidence_image_path=saved_path,
                user_description="Major pipe leak",
                submission_id="phase6-sub-1",
            )

            self.assertEqual(first.id, duplicate.id)
            self.assertEqual(store.get_summary_stats()["total"], 1)
            fetched = store.get_report(first.id)
            self.assertEqual(fetched.evidence_image_path, saved_path)

    def test_consistency_matching_garbage_and_streetlight(self):
        mm_garbage = _sample_multimodal("garbage accumulation", "High")
        check_g = validate_complaint_consistency(
            mm_garbage.vision_analysis,
            "Overflowing garbage near market entrance",
            multimodal_result=mm_garbage,
        )
        self.assertFalse(check_g.is_mismatch)
        self.assertEqual(check_g.status, "Match")

        mm_light = _sample_multimodal("broken streetlight", "Medium")
        check_l = validate_complaint_consistency(
            mm_light.vision_analysis,
            "Broken street light pole making road dark",
            multimodal_result=mm_light,
        )
        self.assertFalse(check_l.is_mismatch)

    def test_consistency_flags_garbage_image_with_streetlight_description(self):
        mm = _sample_multimodal("garbage accumulation", "High")
        mm.agreement_status = "Contradiction"
        mm.contradictions_or_inconsistencies = [
            "Image shows garbage accumulation, while citizen described a broken streetlight."
        ]
        check = validate_complaint_consistency(
            mm.vision_analysis,
            "The streetlight is broken near the park",
            multimodal_result=mm,
        )
        self.assertTrue(check.is_mismatch)
        self.assertIn("mismatch", check.warning_message.lower())

        # Also verify fallback check when multimodal_result is absent
        fallback_check = validate_complaint_consistency(
            mm.vision_analysis,
            "The broken streetlight is causing darkness",
            multimodal_result=None,
        )
        self.assertTrue(fallback_check.is_mismatch)
        self.assertIn("Broken Streetlight", fallback_check.warning_message)

    def test_citizen_category_correction_updates_complaint_consistently(self):
        mm = _sample_multimodal("garbage accumulation", "High")
        loc = LocationDetails(latitude=19.076, longitude=72.877, address="Park Avenue")
        comp = generate_structured_complaint(
            analysis=mm.vision_analysis,
            location=loc,
            user_description="Streetlight is broken near the park",
            multimodal_result=mm,
            confirmed_category="broken streetlight",
        )
        self.assertEqual(comp.issue_category, "Broken Streetlight")
        self.assertIn("Street Lighting", comp.department)
        self.assertIn("Broken Streetlight", comp.subject)
        self.assertIn("lighting", comp.recommended_action.lower())
        self.assertEqual(comp.user_description, "Streetlight is broken near the park")
        self.assertTrue(any("confirmed/corrected" in f for f in comp.ai_findings))

    def test_sequential_section_numbering_in_text_export(self):
        mm = _sample_multimodal("pothole", "Medium", with_guidelines=False)
        loc = LocationDetails(latitude=19.076, longitude=72.877, address="Main Rd")
        # Plain Vision-only complaint (no ai_findings) must number 1..6 sequentially!
        comp = generate_structured_complaint(mm.vision_analysis, loc, "Pothole on Main Rd")
        text = format_complaint_text(comp, report_code="CS-TEST-SEQ")
        for n in range(1, 7):
            self.assertIn(f"\n{n}. ", text)
        self.assertNotIn("\n7. ", text)


if __name__ == "__main__":
    unittest.main()
