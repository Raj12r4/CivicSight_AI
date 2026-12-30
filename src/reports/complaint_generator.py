"""Structured municipal complaint generator for CivicSight AI.

Combines Gemini's visual analysis with separately captured user location
details and citizen description to produce an organized, honest complaint draft.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, List, Optional

from src.reports.models import LocationDetails, StructuredComplaint
from src.vision.analyzer import CivicIssueAnalysis


@dataclass
class ConsistencyCheck:
    """Result of validating agreement between citizen text and AI image analysis."""

    status: str  # "Match", "Partial Match", "Contradiction", "Insufficient Evidence"
    is_mismatch: bool
    warning_message: str = ""
    contradictions: List[str] = field(default_factory=list)


# Lightweight phrase hints used ONLY to flag obvious contradictions if no
# Phase 5 multimodal result is present (never used to override AI classification).
_CATEGORY_TEXT_SIGNALS = {
    "pothole": ("pothole", "pot hole", "road hole"),
    "garbage accumulation": ("garbage", "trash", "rubbish", "waste pile", "dumping"),
    "broken streetlight": ("streetlight", "street light", "lamp post", "dark street"),
    "blocked drainage": ("blocked drain", "drainage", "clogged drain", "storm drain"),
    "water leakage": ("water leak", "leaking pipe", "burst pipe", "water pipe"),
    "damaged footpath": ("footpath", "sidewalk", "pavement broken"),
    "overflowing manhole": ("manhole", "sewer overflow", "open manhole"),
    "fallen trees": ("fallen tree", "tree branch", "uprooted tree"),
    "damaged traffic signs": ("traffic sign", "road sign", "signboard"),
}


def validate_complaint_consistency(
    analysis: CivicIssueAnalysis,
    user_description: str = "",
    multimodal_result: Optional[Any] = None,
) -> ConsistencyCheck:
    """Check whether citizen description and AI visual observations agree."""
    if multimodal_result is not None:
        status = getattr(multimodal_result, "agreement_status", "Insufficient Evidence")
        conflicts = list(getattr(multimodal_result, "contradictions_or_inconsistencies", []) or [])
        if status == "Contradiction" or conflicts:
            reason = conflicts[0] if conflicts else (
                getattr(multimodal_result, "consistency_explanation", "")
                or "Your description does not appear to match what is visible in the uploaded photo."
            )
            return ConsistencyCheck(
                status="Contradiction",
                is_mismatch=True,
                warning_message=(
                    f"Possible mismatch detected: {reason} "
                    "Please review and confirm or correct the issue category before generating the complaint."
                ),
                contradictions=conflicts,
            )
        return ConsistencyCheck(status=status, is_mismatch=False, contradictions=[])

    # Lightweight fallback when only Vision analysis is available
    desc_lower = re.sub(r"\s+", " ", (user_description or "").lower()).strip()
    if desc_lower:
        mentioned = [
            cat
            for cat, phrases in _CATEGORY_TEXT_SIGNALS.items()
            if any(p in desc_lower for p in phrases)
        ]
        if mentioned and analysis.issue_category not in mentioned:
            mentioned_label = mentioned[0].title()
            detected_label = analysis.issue_category.title()
            msg = (
                f"Your description mentions '{mentioned_label}', while the photo "
                f"analysis detected '{detected_label}'."
            )
            return ConsistencyCheck(
                status="Contradiction",
                is_mismatch=True,
                warning_message=(
                    f"Possible mismatch detected: {msg} "
                    "Please confirm or correct the category before generating the complaint."
                ),
                contradictions=[msg],
            )
    return ConsistencyCheck(status="Insufficient Evidence" if not desc_lower else "Match", is_mismatch=False)

DEPARTMENT_MAP = {
    "pothole": "Roads & Public Works Department",
    "road damage": "Roads & Public Works Department",
    "damaged footpath": "Roads & Public Works Department",
    "garbage accumulation": "Solid Waste Management & Sanitation Department",
    "broken streetlight": "Electrical & Street Lighting Department",
    "blocked drainage": "Stormwater Drainage & Sewerage Department",
    "overflowing manhole": "Stormwater Drainage & Sewerage Department",
    "water leakage": "Water Supply & Pipeline Maintenance Department",
    "fallen trees": "Parks, Gardens & Urban Forestry Department",
    "damaged traffic signs": "Traffic Engineering & Road Safety Department",
    "other": "Municipal Grievance Redressal Cell",
}

ACTION_MAP = {
    "pothole": (
        "Schedule a field inspection to verify pothole dimensions and carry out "
        "patch repair or resurfacing as appropriate."
    ),
    "road damage": (
        "Conduct an on-site road condition assessment and prioritize structural "
        "repair or temporary safety barricading if needed."
    ),
    "damaged footpath": (
        "Inspect the footpath surface and slabs, barricade hazardous sections if "
        "needed, and restore a safe, accessible pedestrian walkway."
    ),
    "garbage accumulation": (
        "Dispatch a sanitation crew to clear accumulated waste, sanitize the "
        "area, and inspect whether additional collection bins or frequency are needed."
    ),
    "broken streetlight": (
        "Inspect the pole, wiring, and lamp fixture, and restore adequate public "
        "lighting to improve nighttime visibility and safety."
    ),
    "blocked drainage": (
        "Dispatch a drainage maintenance crew to clear the obstruction, inspect "
        "for silt or debris buildup, and restore normal water flow."
    ),
    "overflowing manhole": (
        "Immediately barricade the hazardous manhole area, inspect the sewer line "
        "for blockages or overflow, clean the affected surface, and secure the cover."
    ),
    "water leakage": (
        "Inspect the leaking pipe or valve on site, isolate or repair the leak "
        "promptly to prevent water wastage and road surface damage."
    ),
    "fallen trees": (
        "Dispatch an emergency tree-clearing team to remove the fallen tree or "
        "branches, clear the road/footpath, and check nearby overhead lines for hazards."
    ),
    "damaged traffic signs": (
        "Inspect the damaged or obscured traffic sign and repair, reposition, or "
        "replace it to restore clear guidance for road users."
    ),
    "other": (
        "Assign an inspector to assess the reported civic issue on site and "
        "route it to the responsible municipal section."
    ),
}

HONESTY_DISCLAIMERS = [
    (
        "Location coordinates and address were provided/selected by the user on "
        "the map; they were NOT verified by AI from the photograph."
    ),
    (
        "Physical measurements (such as depth, width, or exact volume) cannot be "
        "determined from an ordinary photograph and require field inspection."
    ),
]


def _format_location_summary(location: LocationDetails) -> str:
    coords = f"{location.latitude:.6f}, {location.longitude:.6f}"
    if location.address.strip():
        return f"{location.address.strip()} (Lat/Lon: {coords})"
    return f"Coordinates: {coords} (no street address provided)"


def _generate_complaint_id() -> str:
    return f"CMP-{datetime.now(timezone.utc).strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"


def generate_structured_complaint(
    analysis: CivicIssueAnalysis,
    location: LocationDetails,
    user_description: str = "",
    *,
    multimodal_result: Optional[Any] = None,
    image_filename: str = "",
    confirmed_category: Optional[str] = None,
    confirmed_custom_label: Optional[str] = None,
) -> StructuredComplaint:
    """Build a structured municipal complaint from Phase 5 analysis + location inputs.

    If `confirmed_category` is provided (for example after the citizen corrects a
    mismatch), subject, category, department, and recommended corrective action
    are updated consistently without modifying the original description or AI facts.
    """
    category = (confirmed_category or analysis.issue_category).strip().lower()
    custom_label = (
        confirmed_custom_label
        if confirmed_category is not None
        else analysis.custom_issue_label
    )
    if category == "other" and custom_label and custom_label.strip():
        category_title = f"Other ({custom_label.strip()})"
    else:
        category_title = category.title()
    severity = analysis.estimated_severity
    department = DEPARTMENT_MAP.get(category, DEPARTMENT_MAP["other"])
    recommended_action = ACTION_MAP.get(category, ACTION_MAP["other"])
    location_summary = _format_location_summary(location)

    short_location = location.address.strip() or f"{location.latitude:.4f}, {location.longitude:.4f}"
    subject = f"[{severity} Severity] {category_title} Report — {short_location}"

    disclaimers = list(analysis.limitations_and_uncertainty)
    for note in HONESTY_DISCLAIMERS:
        if note not in disclaimers:
            disclaimers.append(note)

    cleaned_description = (
        user_description.strip()
        or (
            multimodal_result.citizen_complaint_summary.strip()
            if multimodal_result is not None and getattr(multimodal_result, "citizen_complaint_summary", "")
            else "No additional description provided by the reporter."
        )
    )

    ai_findings: List[str] = []
    guideline_references: List[dict] = []
    guidelines_note = ""

    if multimodal_result is not None:
        if getattr(multimodal_result, "consolidated_understanding", ""):
            ai_findings.append(
                f"Multimodal Understanding: {multimodal_result.consolidated_understanding}"
            )
        agreement = getattr(multimodal_result, "agreement_status", "")
        conf = getattr(multimodal_result, "confidence_score", None)
        if agreement:
            conf_str = f" (AI confidence: {conf * 100:.0f}%)" if isinstance(conf, (int, float)) else ""
            ai_findings.append(f"Image–Description Consistency: {agreement}{conf_str}.")
        for conflict in getattr(multimodal_result, "contradictions_or_inconsistencies", []) or []:
            ai_findings.append(f"Inconsistency noted: {conflict}")
        missing = getattr(multimodal_result, "missing_information", []) or []
        if missing:
            ai_findings.append("Missing information noted: " + "; ".join(missing))

        for g in getattr(multimodal_result, "municipal_guidelines", []) or []:
            guideline_references.append(
                {
                    "rank": getattr(g, "rank", None),
                    "filename": getattr(g, "filename", "Unknown PDF"),
                    "document_id": getattr(g, "document_id", ""),
                    "chunk_id": getattr(g, "chunk_id", "N/A"),
                    "page_number": getattr(g, "page_number", None),
                    "score": float(getattr(g, "score", 0.0)),
                    "excerpt": getattr(g, "excerpt", ""),
                }
            )
        guidelines_note = getattr(multimodal_result, "guidelines_note", "")

    if confirmed_category and confirmed_category.strip().lower() != analysis.issue_category:
        ai_findings.insert(
            0,
            f"Citizen confirmed/corrected category to '{category_title}' "
            f"(AI visual estimate was '{analysis.issue_category.title()}').",
        )

    return StructuredComplaint(
        complaint_id=_generate_complaint_id(),
        subject=subject,
        department=department,
        issue_category=category_title,
        estimated_severity=severity,
        location_summary=location_summary,
        latitude=location.latitude,
        longitude=location.longitude,
        user_description=cleaned_description,
        visual_observations=list(analysis.visible_observations),
        ai_findings=ai_findings,
        safety_concerns=list(analysis.safety_concerns),
        guideline_references=guideline_references,
        guidelines_note=guidelines_note,
        evidence_image_filename=(image_filename or "").strip(),
        limitations_and_disclaimers=disclaimers,
        recommended_action=recommended_action,
    )


def format_complaint_text(complaint: StructuredComplaint, report_code: str = "") -> str:
    """Render a StructuredComplaint as a clean downloadable plain-text letter."""
    lines = [
        "CIVICSIGHT AI — STRUCTURED MUNICIPAL COMPLAINT",
        "=" * 52,
    ]
    if report_code:
        lines.append(f"Reference ID : {report_code}")
    section_num = 1
    lines.extend(
        [
            f"Generated At : {complaint.generated_at}",
            f"To           : {complaint.department}",
            f"Subject      : {complaint.subject}",
            f"Category     : {complaint.issue_category}",
            f"Severity     : {complaint.estimated_severity} (visual estimate)",
            f"Location     : {complaint.location_summary}",
            "",
            f"{section_num}. CITIZEN-PROVIDED DESCRIPTION",
            "-" * 52,
            complaint.user_description,
            "",
        ]
    )
    section_num += 1

    lines.extend(
        [
            f"{section_num}. AI VISUAL OBSERVATIONS",
            "-" * 52,
        ]
    )
    if complaint.visual_observations:
        for item in complaint.visual_observations:
            lines.append(f"- {item}")
    else:
        lines.append("- No specific visual observations listed.")
    section_num += 1

    lines.extend(["", f"{section_num}. POTENTIAL PUBLIC SAFETY CONCERNS", "-" * 52])
    if complaint.safety_concerns:
        for item in complaint.safety_concerns:
            lines.append(f"- {item}")
    else:
        lines.append("- No specific safety concerns listed.")
    section_num += 1

    if complaint.ai_findings:
        lines.extend(["", f"{section_num}. AI-GENERATED MULTIMODAL FINDINGS", "-" * 52])
        for item in complaint.ai_findings:
            lines.append(f"- {item}")
        section_num += 1

    lines.extend(
        [
            "",
            f"{section_num}. RECOMMENDED CORRECTIVE ACTION",
            "-" * 52,
            complaint.recommended_action,
        ]
    )
    section_num += 1

    lines.extend(["", f"{section_num}. MUNICIPAL GUIDELINE REFERENCES", "-" * 52])
    if complaint.guideline_references:
        for ref in complaint.guideline_references:
            page_str = f" | Page: {ref['page_number']}" if ref.get("page_number") else ""
            lines.append(
                f"- {ref.get('filename', 'Unknown PDF')} (Chunk ID: {ref.get('chunk_id', 'N/A')}{page_str}, "
                f"Score: {float(ref.get('score', 0.0)):.4f})"
            )
    else:
        lines.append(
            f"- {complaint.guidelines_note or 'No strongly matching municipal guideline found.'}"
        )
    section_num += 1

    lines.extend(
        [
            "",
            f"{section_num}. LIMITATIONS & DISCLAIMERS",
            "-" * 52,
        ]
    )
    for note in complaint.limitations_and_disclaimers:
        lines.append(f"- {note}")

    lines.append("")
    return "\n".join(lines)
