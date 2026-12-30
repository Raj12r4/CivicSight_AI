"""Unit and integration tests for Phase 5 Multimodal Integration.

Covers all 8 required scenarios offline using mocked Gemini Vision, RAG, and
synthesis responses while validating real Pydantic schemas and pipeline flow.
"""

import json
import unittest
from unittest.mock import MagicMock

from src.multimodal import (
    MultimodalAnalysisResult,
    MultimodalSynthesis,
    build_synthesis_prompt,
    parse_synthesis_response,
    run_multimodal_analysis,
    synthesize_multimodal_reasoning,
)
from src.rag import RetrievalError, RetrievedChunk
from src.vision.analyzer import (
    CivicIssueAnalysis,
    InvalidResponseError,
    VisionAnalysisError,
)


def _sample_vision(category="garbage accumulation", severity="Medium") -> CivicIssueAnalysis:
    return CivicIssueAnalysis(
        issue_category=category,
        visible_observations=["Pile of plastic and food waste beside the roadside kerb"],
        estimated_issue_count=1,
        estimated_severity=severity,
        safety_concerns=["Potential hygiene hazard and pest attraction"],
        limitations_and_uncertainty=["Exact volume cannot be measured from a single photo"],
    )


def _sample_chunks() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            rank=1,
            text="Waste storage areas shall be covered and cleaned regularly to prevent leachate.",
            filename="Municipal_Guideline_.pdf",
            document_id="doc_1",
            chunk_id=330,
            score=0.6123,
        )
    ]


def _sample_synthesis(
    agreement="Match",
    contradictions=None,
    missing=None,
    confidence=0.84,
) -> MultimodalSynthesis:
    return MultimodalSynthesis(
        citizen_complaint_summary="Citizen reports overflowing garbage near market gate for 3 days.",
        agreement_status=agreement,
        consistency_explanation="Visual waste accumulation aligns with the citizen report.",
        contradictions_or_inconsistencies=contradictions or [],
        consolidated_understanding=(
            "Both visual evidence and citizen text indicate garbage accumulation; "
            "retrieved municipal guidelines outline proper waste storage rules."
        ),
        missing_information=missing or ["Exact street address"],
        confidence_score=confidence,
    )


class TestMultimodalIntegration(unittest.TestCase):
    def test_1_image_and_description_match_with_guidelines(self):
        result = run_multimodal_analysis(
            b"fake-image",
            description="Overflowing garbage near market gate for 3 days",
            vision_fn=lambda *a, **k: _sample_vision("garbage accumulation"),
            retriever_fn=lambda *a, **k: _sample_chunks(),
            synthesis_fn=lambda *a, **k: _sample_synthesis("Match", confidence=0.88),
        )

        self.assertIsInstance(result, MultimodalAnalysisResult)
        self.assertEqual(result.detected_issue_category, "garbage accumulation")
        self.assertEqual(result.agreement_status, "Match")
        self.assertEqual(result.guidelines_status, "retrieved")
        self.assertEqual(len(result.municipal_guidelines), 1)
        self.assertEqual(result.municipal_guidelines[0].chunk_id, 330)
        self.assertAlmostEqual(result.confidence_score, 0.88)

    def test_2_image_and_description_contradiction(self):
        result = run_multimodal_analysis(
            b"fake-image",
            description="There is a broken streetlight on my road",
            vision_fn=lambda *a, **k: _sample_vision("pothole"),
            retriever_fn=lambda *a, **k: [],
            synthesis_fn=lambda *a, **k: _sample_synthesis(
                agreement="Contradiction",
                contradictions=["Image shows a pothole, while description reports a broken streetlight."],
                confidence=0.35,
            ),
        )

        self.assertEqual(result.agreement_status, "Contradiction")
        self.assertEqual(len(result.contradictions_or_inconsistencies), 1)
        self.assertLess(result.confidence_score, 0.5)

    def test_3_relevant_guidelines_retrieved_and_kept_distinct_in_prompt(self):
        vision = _sample_vision("garbage accumulation")
        prompt = build_synthesis_prompt(
            analysis=vision,
            citizen_description="Waste pile near bus stand",
            guidelines=[],
            guidelines_status="no_strong_match",
            guidelines_note="No strongly matching municipal guideline found.",
        )
        self.assertIn("[SOURCE 1: VISUAL EVIDENCE", prompt)
        self.assertIn("[SOURCE 2: CITIZEN DESCRIPTION]", prompt)
        self.assertIn("[SOURCE 3: MUNICIPAL GUIDELINES", prompt)
        self.assertIn("NEVER treat municipal guidelines", prompt)

    def test_4_no_relevant_guidelines_available(self):
        result = run_multimodal_analysis(
            b"fake-image",
            description="Small pothole in lane",
            vision_fn=lambda *a, **k: _sample_vision("pothole"),
            retriever_fn=lambda *a, **k: [],
            synthesis_fn=lambda *a, **k: _sample_synthesis("Match", confidence=0.68),
        )
        self.assertEqual(result.guidelines_status, "no_strong_match")
        self.assertEqual(result.municipal_guidelines, [])
        self.assertIn("No strongly matching municipal guideline found", result.guidelines_note)

    def test_5_image_analysis_failure_propagates_cleanly(self):
        def failing_vision(*args, **kwargs):
            raise VisionAnalysisError("Image analysis failed cleanly")

        with self.assertRaises(VisionAnalysisError):
            run_multimodal_analysis(
                b"corrupt",
                description="Garbage pile",
                vision_fn=failing_vision,
                retriever_fn=lambda *a, **k: _sample_chunks(),
                synthesis_fn=lambda *a, **k: _sample_synthesis(),
            )

    def test_6_rag_retrieval_failure_degrades_gracefully(self):
        def failing_retriever(*args, **kwargs):
            raise RetrievalError("FAISS index missing")

        result = run_multimodal_analysis(
            b"fake-image",
            description="Garbage pile near school",
            vision_fn=lambda *a, **k: _sample_vision("garbage accumulation"),
            retriever_fn=failing_retriever,
            synthesis_fn=lambda *a, **k: _sample_synthesis("Match", confidence=0.62),
        )
        self.assertEqual(result.guidelines_status, "retrieval_error")
        self.assertEqual(result.municipal_guidelines, [])
        self.assertIn("unavailable evidence", result.guidelines_note.lower())

    def test_7_invalid_gemini_synthesis_response_raises_error(self):
        with self.assertRaises(InvalidResponseError):
            parse_synthesis_response("{not valid json")

        with self.assertRaises(InvalidResponseError):
            parse_synthesis_response(json.dumps({"agreement_status": "Match"}))

        mock_client = MagicMock()
        mock_resp = MagicMock()
        mock_resp.text = "   "
        mock_client.models.generate_content.return_value = mock_resp

        with self.assertRaises(InvalidResponseError):
            synthesize_multimodal_reasoning(
                analysis=_sample_vision(),
                citizen_description="Garbage pile",
                guidelines=[],
                guidelines_status="no_strong_match",
                guidelines_note="No match",
                client=mock_client,
                sleep_fn=lambda _: None,
            )

    def test_8_partial_information_empty_description(self):
        result = run_multimodal_analysis(
            b"fake-image",
            description="",
            vision_fn=lambda *a, **k: _sample_vision("water leakage"),
            retriever_fn=lambda *a, **k: [],
            synthesis_fn=lambda *a, **k: _sample_synthesis(
                agreement="Insufficient Evidence",
                missing=["Citizen description", "Duration of the leak", "Exact location"],
                confidence=0.42,
            ),
        )
        self.assertEqual(result.agreement_status, "Insufficient Evidence")
        self.assertGreaterEqual(len(result.missing_information), 2)
        self.assertLess(result.confidence_score, 0.5)


if __name__ == "__main__":
    unittest.main()
