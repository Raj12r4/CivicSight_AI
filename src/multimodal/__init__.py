"""Multimodal integration package combining Vision, Citizen Text, and RAG."""

from src.multimodal.integrator import (
    AgreementStatus,
    GuidelinesStatus,
    MultimodalAnalysisResult,
    MultimodalSynthesis,
    MunicipalGuidelineEvidence,
    build_synthesis_prompt,
    parse_synthesis_response,
    run_multimodal_analysis,
    synthesize_multimodal_reasoning,
)

__all__ = [
    "AgreementStatus",
    "GuidelinesStatus",
    "MultimodalAnalysisResult",
    "MultimodalSynthesis",
    "MunicipalGuidelineEvidence",
    "build_synthesis_prompt",
    "parse_synthesis_response",
    "run_multimodal_analysis",
    "synthesize_multimodal_reasoning",
]
