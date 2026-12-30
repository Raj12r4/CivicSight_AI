"""Phase 5 Multimodal Integration Engine for CivicSight AI.

Combines three strictly separated evidence sources into one validated analysis:
1. Gemini Vision image analysis (`src/vision/analyzer.py`)
2. Citizen-provided text description
3. Municipal guideline excerpts retrieved via FAISS RAG (`src/rag/retriever.py`)

Reuses existing Gemini configuration, retry/timeout/fallback helpers, and RAG
functions without duplicating AI modules or exposing API keys.
"""

from __future__ import annotations

import time
from typing import Any, Callable, List, Literal, Optional, Sequence

from pydantic import BaseModel, Field, ValidationError

from app.config import (
    GEMINI_FALLBACK_MODEL,
    GEMINI_MAX_RETRIES,
    GEMINI_MODEL,
    GEMINI_REQUEST_TIMEOUT_SECONDS,
    GEMINI_RETRY_BASE_DELAY,
    RAG_MIN_RELEVANCE_SCORE,
    RAG_TOP_K,
)
from src.rag import RetrievalError, RetrievedChunk, build_rag_query, retrieve_relevant_chunks
from src.vision.analyzer import (
    CivicIssueAnalysis,
    InvalidResponseError,
    ServiceUnavailableError,
    VisionAnalysisError,
    _build_attempt_plan,
    _resolve_api_key,
    analyze_civic_image,
    format_user_friendly_error,
    is_retryable_error,
)

AgreementStatus = Literal[
    "Match",
    "Partial Match",
    "Contradiction",
    "Insufficient Evidence",
]

GuidelinesStatus = Literal["retrieved", "no_strong_match", "retrieval_error"]

SYNTHESIS_PROMPT_TEMPLATE = """\
You are CivicSight AI's multimodal reasoning engine.

You are given THREE DISTINCT information sources about a reported civic issue.
Keep them strictly separate in your reasoning.

Rules you MUST follow:
1. NEVER treat municipal guidelines ([SOURCE 3]) as visual evidence from the photo.
2. NEVER invent facts, street addresses, exact measurements, or regulations that
   are not present in the sources below.
3. Compare [SOURCE 1: VISUAL EVIDENCE] and [SOURCE 2: CITIZEN DESCRIPTION]:
   - Set `agreement_status` to "Match" when they clearly describe the same issue.
   - Set "Partial Match" when they overlap but differ in detail or completeness.
   - Set "Contradiction" when they refer to different civic issues or conflict.
   - Set "Insufficient Evidence" when the citizen description is empty or visual
     evidence is too limited to compare.
4. Preserve the original meaning of the citizen's complaint in `citizen_complaint_summary`
   (including location note, duration, or impact ONLY if mentioned by the citizen).
   If no description was provided, state that explicitly.
5. List any contradictions or inconsistencies explicitly in `contradictions_or_inconsistencies`.
6. Use [SOURCE 3: MUNICIPAL GUIDELINES] only as supporting policy context when
   present. If [SOURCE 3] indicates no guidelines were retrieved or retrieval
   was unavailable, do NOT fabricate regulations—mention that clearly instead.
7. List missing details needed for a more reliable municipal assessment in
   `missing_information` (e.g., exact location, duration, clearer angle, or
   relevant policy documents).
8. Provide an honest `confidence_score` between 0.0 and 1.0 (lower it when
   information is partial, contradictory, or guidelines are unavailable).

[SOURCE 1: VISUAL EVIDENCE — Gemini Vision]
Category: {category}
Custom Label: {custom_label}
Estimated Severity: {severity}
Visible Issue Count: {issue_count}
Visible Observations:
{observations}
Potential Safety Concerns:
{safety_concerns}
Visual Limitations:
{limitations}

[SOURCE 2: CITIZEN DESCRIPTION]
{citizen_description}

[SOURCE 3: MUNICIPAL GUIDELINES — FAISS RAG]
Status: {guidelines_status}
{guidelines_context}
"""


class MunicipalGuidelineEvidence(BaseModel):
    """Supporting municipal guideline excerpt retrieved from the vector store."""

    rank: int
    filename: str
    document_id: str = ""
    chunk_id: int
    score: float
    excerpt: str


class MultimodalSynthesis(BaseModel):
    """Validated JSON structure returned by Gemini for unified multimodal reasoning."""

    citizen_complaint_summary: str = Field(
        description="Concise summary preserving the citizen's stated complaint details."
    )
    agreement_status: AgreementStatus = Field(
        description="Whether image evidence and citizen description agree."
    )
    consistency_explanation: str = Field(
        description="Brief explanation comparing visual evidence and citizen text."
    )
    contradictions_or_inconsistencies: List[str] = Field(
        default_factory=list,
        description="Specific conflicts or mismatches between image and description.",
    )
    consolidated_understanding: str = Field(
        description="Combined interpretation keeping visual, citizen, and policy sources distinct."
    )
    missing_information: List[str] = Field(
        default_factory=list,
        description="Missing facts or evidence needed for a more reliable assessment.",
    )
    confidence_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Overall confidence score between 0.0 and 1.0.",
    )


class MultimodalAnalysisResult(BaseModel):
    """Complete Phase 5 output passed to the Streamlit frontend."""

    detected_issue_category: str
    custom_issue_label: Optional[str] = None
    estimated_severity: str
    image_analysis_summary: str
    citizen_complaint_summary: str
    visual_evidence: List[str] = Field(default_factory=list)
    safety_concerns: List[str] = Field(default_factory=list)
    limitations_and_uncertainty: List[str] = Field(default_factory=list)
    municipal_guidelines: List[MunicipalGuidelineEvidence] = Field(default_factory=list)
    guidelines_status: GuidelinesStatus
    guidelines_note: str
    agreement_status: AgreementStatus
    consistency_explanation: str
    contradictions_or_inconsistencies: List[str] = Field(default_factory=list)
    consolidated_understanding: str
    missing_information: List[str] = Field(default_factory=list)
    confidence_score: float = Field(ge=0.0, le=1.0)
    vision_analysis: CivicIssueAnalysis


def _format_bullets(items: Sequence[str], fallback: str) -> str:
    cleaned = [item.strip() for item in items if item and item.strip()]
    if not cleaned:
        return f"- {fallback}"
    return "\n".join(f"- {item}" for item in cleaned)


def _format_image_summary(analysis: CivicIssueAnalysis) -> str:
    if (
        analysis.issue_category == "other"
        and analysis.custom_issue_label
        and analysis.custom_issue_label.strip()
    ):
        cat_label = f"Other ({analysis.custom_issue_label.strip()})"
    else:
        cat_label = analysis.issue_category.title()

    count_text = (
        f" Approximately {analysis.estimated_issue_count} visible issue(s) identified."
        if analysis.estimated_issue_count is not None
        else " Exact issue count is not determinable from the image."
    )
    obs_text = (
        f" Key visual observation: {analysis.visible_observations[0]}"
        if analysis.visible_observations
        else ""
    )
    return (
        f"Detected category: {cat_label} (visual severity estimate: "
        f"{analysis.estimated_severity}).{count_text}{obs_text}"
    )


def _chunks_to_evidence(chunks: Sequence[RetrievedChunk]) -> List[MunicipalGuidelineEvidence]:
    return [
        MunicipalGuidelineEvidence(
            rank=chunk.rank,
            filename=chunk.filename,
            document_id=chunk.document_id,
            chunk_id=chunk.chunk_id,
            score=chunk.score,
            excerpt=chunk.text,
        )
        for chunk in chunks
    ]


def build_synthesis_prompt(
    analysis: CivicIssueAnalysis,
    citizen_description: str,
    guidelines: Sequence[MunicipalGuidelineEvidence],
    guidelines_status: GuidelinesStatus,
    guidelines_note: str,
) -> str:
    """Build the multimodal synthesis prompt with clearly separated evidence sources."""
    if guidelines:
        guidelines_context = "\n\n".join(
            f"[Excerpt #{g.rank} | Source: {g.filename} | Chunk ID: {g.chunk_id} | "
            f"Cosine Score: {g.score:.4f}]\n{g.excerpt[:700]}"
            for g in guidelines
        )
    else:
        guidelines_context = guidelines_note

    return SYNTHESIS_PROMPT_TEMPLATE.format(
        category=analysis.issue_category,
        custom_label=analysis.custom_issue_label or "None",
        severity=analysis.estimated_severity,
        issue_count=(
            str(analysis.estimated_issue_count)
            if analysis.estimated_issue_count is not None
            else "Not determinable"
        ),
        observations=_format_bullets(
            analysis.visible_observations, "No specific visual observations returned."
        ),
        safety_concerns=_format_bullets(
            analysis.safety_concerns, "No specific safety concerns identified."
        ),
        limitations=_format_bullets(
            analysis.limitations_and_uncertainty, "No specific limitations noted."
        ),
        citizen_description=citizen_description.strip() or "(No citizen description provided.)",
        guidelines_status=guidelines_status,
        guidelines_context=guidelines_context,
    )


def parse_synthesis_response(raw_text: Optional[str]) -> MultimodalSynthesis:
    """Validate raw JSON text from Gemini against `MultimodalSynthesis`."""
    if not raw_text or not raw_text.strip():
        raise InvalidResponseError(
            "The AI multimodal integration step returned an empty response. Please try again."
        )
    try:
        return MultimodalSynthesis.model_validate_json(raw_text)
    except ValidationError as exc:
        raise InvalidResponseError(
            "The AI multimodal integration step returned an incomplete or unexpected "
            "response format. Please try again."
        ) from exc


def synthesize_multimodal_reasoning(
    analysis: CivicIssueAnalysis,
    citizen_description: str,
    guidelines: Sequence[MunicipalGuidelineEvidence],
    guidelines_status: GuidelinesStatus,
    guidelines_note: str,
    *,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    fallback_model: Optional[str] = None,
    max_retries: int = GEMINI_MAX_RETRIES,
    retry_base_delay: float = GEMINI_RETRY_BASE_DELAY,
    timeout_seconds: float = GEMINI_REQUEST_TIMEOUT_SECONDS,
    client: Any = None,
    sleep_fn: Any = time.sleep,
) -> MultimodalSynthesis:
    """Run unified Gemini reasoning across image analysis, citizen text, and RAG guidelines."""
    prompt = build_synthesis_prompt(
        analysis=analysis,
        citizen_description=citizen_description,
        guidelines=guidelines,
        guidelines_status=guidelines_status,
        guidelines_note=guidelines_note,
    )
    selected_primary = (model or GEMINI_MODEL).strip()
    selected_fallback = (
        GEMINI_FALLBACK_MODEL if fallback_model is None else fallback_model
    )
    max_attempts = max(1, int(max_retries))
    attempt_plan = _build_attempt_plan(selected_primary, selected_fallback, max_attempts)

    from google.genai import types

    resolved_key = ""
    if client is None:
        resolved_key = _resolve_api_key(api_key)
        from google import genai

        http_options = types.HttpOptions(
            timeout=max(1000, int(timeout_seconds * 1000)),
            retry_options=types.HttpRetryOptions(attempts=1),
        )
        client = genai.Client(api_key=resolved_key, http_options=http_options)

    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=MultimodalSynthesis,
        temperature=0.2,
    )

    last_error: Optional[Exception] = None
    last_model = selected_primary

    for attempt_idx, model_name in enumerate(attempt_plan, start=1):
        last_model = model_name
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=[prompt],
                config=config,
            )
            return parse_synthesis_response(getattr(response, "text", None))
        except VisionAnalysisError:
            raise
        except Exception as exc:
            last_error = exc
            if not is_retryable_error(exc):
                raise VisionAnalysisError(
                    format_user_friendly_error(exc, resolved_key)
                ) from exc
            if attempt_idx < len(attempt_plan):
                delay = retry_base_delay * (2 ** (attempt_idx - 1))
                if delay > 0:
                    sleep_fn(delay)

    friendly = (
        format_user_friendly_error(last_error, resolved_key)
        if last_error
        else "The AI service is temporarily unavailable."
    )
    raise ServiceUnavailableError(
        f"{friendly} (Stopped after {len(attempt_plan)} attempts; last model tried: {last_model}.)"
    ) from last_error


def run_multimodal_analysis(
    image_source: Any,
    description: str = "",
    *,
    category_hint: str = "",
    top_k: int = RAG_TOP_K,
    min_score: float = RAG_MIN_RELEVANCE_SCORE,
    embedding_model: Any = None,
    vision_fn: Optional[Callable[..., CivicIssueAnalysis]] = None,
    retriever_fn: Optional[Callable[..., List[RetrievedChunk]]] = None,
    synthesis_fn: Optional[Callable[..., MultimodalSynthesis]] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    fallback_model: Optional[str] = None,
    client: Any = None,
) -> MultimodalAnalysisResult:
    """Execute the complete Phase 5 multimodal pipeline end-to-end.

    Steps:
        1. Run Gemini Vision image analysis (`analyze_civic_image`).
        2. Build a semantic search query combining category, description, and observations.
        3. Retrieve top-k municipal guideline chunks via FAISS RAG (graceful fallback on error).
        4. Run unified Gemini multimodal reasoning keeping all 3 sources separate.
        5. Return a validated `MultimodalAnalysisResult`.
    """
    # Step 1: Image analysis (errors propagate cleanly to caller/UI)
    active_vision_fn = vision_fn or analyze_civic_image
    vision_analysis = active_vision_fn(
        image_source,
        description=description,
        category_hint=category_hint,
        api_key=api_key,
        model=model,
        fallback_model=fallback_model,
        client=client,
    )

    # Step 2: Construct semantic search query
    rag_query = build_rag_query(
        issue_category=vision_analysis.issue_category,
        user_description=description,
        observations=vision_analysis.visible_observations,
        custom_issue_label=vision_analysis.custom_issue_label,
    )

    # Step 3: Retrieve supporting municipal guidelines (never crashes pipeline if unavailable)
    active_retriever_fn = retriever_fn or retrieve_relevant_chunks
    guidelines: List[MunicipalGuidelineEvidence] = []
    guidelines_status: GuidelinesStatus = "no_strong_match"
    guidelines_note = (
        "No strongly matching municipal guideline found. This means supporting policy "
        "text was unavailable in the indexed documents, not that the issue does not exist."
    )

    if rag_query:
        try:
            chunks = active_retriever_fn(
                query=rag_query,
                top_k=top_k,
                min_score=min_score,
                embedding_model=embedding_model,
            )
            if chunks:
                guidelines = _chunks_to_evidence(chunks)
                guidelines_status = "retrieved"
                guidelines_note = (
                    f"Retrieved {len(guidelines)} supporting municipal guideline "
                    f"excerpt(s) (cosine similarity >= {min_score:.2f})."
                )
        except RetrievalError as exc:
            guidelines_status = "retrieval_error"
            guidelines_note = (
                f"Municipal guideline retrieval is currently unavailable ({exc}). "
                "This indicates unavailable evidence, not that the issue does not exist."
            )
        except Exception:
            guidelines_status = "retrieval_error"
            guidelines_note = (
                "Municipal guideline retrieval failed unexpectedly. "
                "This indicates unavailable evidence, not that the issue does not exist."
            )

    # Step 4: Unified multimodal reasoning
    active_synthesis_fn = synthesis_fn or synthesize_multimodal_reasoning
    synthesis = active_synthesis_fn(
        analysis=vision_analysis,
        citizen_description=description,
        guidelines=guidelines,
        guidelines_status=guidelines_status,
        guidelines_note=guidelines_note,
        api_key=api_key,
        model=model,
        fallback_model=fallback_model,
        client=client,
    )

    # Step 5: Assemble and validate final unified result
    return MultimodalAnalysisResult(
        detected_issue_category=vision_analysis.issue_category,
        custom_issue_label=vision_analysis.custom_issue_label,
        estimated_severity=vision_analysis.estimated_severity,
        image_analysis_summary=_format_image_summary(vision_analysis),
        citizen_complaint_summary=synthesis.citizen_complaint_summary,
        visual_evidence=list(vision_analysis.visible_observations),
        safety_concerns=list(vision_analysis.safety_concerns),
        limitations_and_uncertainty=list(vision_analysis.limitations_and_uncertainty),
        municipal_guidelines=guidelines,
        guidelines_status=guidelines_status,
        guidelines_note=guidelines_note,
        agreement_status=synthesis.agreement_status,
        consistency_explanation=synthesis.consistency_explanation,
        contradictions_or_inconsistencies=list(synthesis.contradictions_or_inconsistencies),
        consolidated_understanding=synthesis.consolidated_understanding,
        missing_information=list(synthesis.missing_information),
        confidence_score=synthesis.confidence_score,
        vision_analysis=vision_analysis,
    )
