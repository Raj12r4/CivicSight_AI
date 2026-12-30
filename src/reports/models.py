"""Data models for Phase 3 location details, complaints, and saved reports.

Keeps user-provided location data strictly separate from Gemini's visual
analysis so the application never implies AI verified the real-world address
or coordinates from a photograph.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal, Optional

from pydantic import BaseModel, Field

from src.vision.analyzer import CivicIssueAnalysis

ReportStatus = Literal["Submitted", "In Review", "Resolved"]


class LocationDetails(BaseModel):
    """User-selected geographical location captured via map or manual input."""

    latitude: float = Field(ge=-90.0, le=90.0)
    longitude: float = Field(ge=-180.0, le=180.0)
    address: str = Field(
        default="",
        description="Optional street address, landmark, or area note provided by the user.",
    )
    source: str = Field(
        default="user_selected",
        description="Origin of the coordinates (always separate from AI image analysis).",
    )


class StructuredComplaint(BaseModel):
    """Formal municipal complaint combining Phase 5 multimodal analysis and location."""

    complaint_id: str = ""
    subject: str
    department: str
    issue_category: str
    estimated_severity: str
    location_summary: str
    latitude: float
    longitude: float
    user_description: str
    visual_observations: list[str] = Field(default_factory=list)
    ai_findings: list[str] = Field(default_factory=list)
    safety_concerns: list[str] = Field(default_factory=list)
    guideline_references: list[dict] = Field(default_factory=list)
    guidelines_note: str = ""
    evidence_image_filename: str = ""
    limitations_and_disclaimers: list[str] = Field(default_factory=list)
    recommended_action: str
    generated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    )


class CivicReport(BaseModel):
    """Persisted civic issue report stored in the local SQLite database."""

    id: Optional[int] = None
    report_code: str
    submission_id: Optional[str] = None
    status: ReportStatus = "Submitted"
    created_at: str
    updated_at: str
    image_filename: str = ""
    image_hash: str = ""
    evidence_image_path: str = ""
    user_description: str = ""
    analysis: CivicIssueAnalysis
    location: LocationDetails
    complaint: StructuredComplaint
