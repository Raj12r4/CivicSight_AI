"""SQLite persistence layer for CivicSight AI submitted reports.

Includes:
- Safe schema migration preserving all existing records and report IDs
- Idempotent submission protection using a unique `submission_id`
- Duplicate report detection using category, normalized description,
  GPS proximity (Haversine distance), and optional image SHA-256 hash
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import uuid
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, Optional, Union

from app.config import EVIDENCE_DIR, REPORTS_DB_PATH, REPORT_STATUSES
from src.reports.models import (
    CivicReport,
    LocationDetails,
    ReportStatus,
    StructuredComplaint,
)
from src.vision.analyzer import CivicIssueAnalysis

_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")
_MULTI_SPACE_RE = re.compile(r"\s+")

DEFAULT_DUPLICATE_DISTANCE_METERS = 100.0
DEFAULT_DESCRIPTION_SIMILARITY = 0.6


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _generate_report_code() -> str:
    return f"CS-{datetime.now(timezone.utc).strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"


def generate_submission_id() -> str:
    """Create a unique idempotency key for a single report submission."""
    return uuid.uuid4().hex


def compute_image_hash(image_bytes: Optional[bytes]) -> str:
    """Return SHA-256 hex digest of image bytes, or empty string if unavailable."""
    if not image_bytes:
        return ""
    return hashlib.sha256(image_bytes).hexdigest()


def save_evidence_image(
    image_bytes: Optional[bytes],
    filename: str,
    reference_code: str,
    *,
    evidence_dir: Optional[Union[str, Path]] = None,
) -> str:
    """Save an attached photographic evidence image and return its local path."""
    if not image_bytes:
        return ""
    target_dir = Path(evidence_dir) if evidence_dir else Path(EVIDENCE_DIR)
    target_dir.mkdir(parents=True, exist_ok=True)
    ext = Path(filename or "evidence.png").suffix.lower()
    if ext not in {".jpg", ".jpeg", ".png", ".webp", ".heif", ".heic", ".mpo"}:
        ext = ".png"
    safe_ref = re.sub(r"[^A-Za-z0-9_-]+", "_", reference_code or "evidence")
    out_path = target_dir / f"{safe_ref}{ext}"
    out_path.write_bytes(image_bytes)
    return str(out_path)


def normalize_description(text: str) -> str:
    """Normalize a report description for resilient duplicate comparison."""
    if not text:
        return ""
    lowered = text.lower().strip()
    cleaned = _NON_ALNUM_RE.sub(" ", lowered)
    return _MULTI_SPACE_RE.sub(" ", cleaned).strip()


def haversine_distance_meters(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
) -> float:
    """Compute great-circle distance in meters between two GPS coordinates."""
    earth_radius_m = 6_371_000.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)

    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return earth_radius_m * c


def description_similarity(text_a: str, text_b: str) -> float:
    """Return similarity score in [0.0, 1.0] between two normalized descriptions."""
    norm_a = normalize_description(text_a)
    norm_b = normalize_description(text_b)
    if not norm_a and not norm_b:
        return 1.0
    if not norm_a or not norm_b:
        return 0.0
    if norm_a == norm_b:
        return 1.0
    return SequenceMatcher(None, norm_a, norm_b).ratio()


class ReportStore:
    """SQLite-backed repository for creating, deduplicating, and querying reports."""

    def __init__(self, db_path: Optional[Union[str, Path]] = None) -> None:
        self.db_path = Path(db_path) if db_path else Path(REPORTS_DB_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS reports (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    report_code TEXT NOT NULL UNIQUE,
                    submission_id TEXT,
                    status TEXT NOT NULL DEFAULT 'Submitted',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    image_filename TEXT NOT NULL DEFAULT '',
                    image_hash TEXT NOT NULL DEFAULT '',
                    evidence_image_path TEXT NOT NULL DEFAULT '',
                    user_description TEXT NOT NULL DEFAULT '',
                    issue_category TEXT NOT NULL,
                    estimated_severity TEXT NOT NULL,
                    latitude REAL NOT NULL,
                    longitude REAL NOT NULL,
                    address TEXT NOT NULL DEFAULT '',
                    analysis_json TEXT NOT NULL,
                    location_json TEXT NOT NULL,
                    complaint_json TEXT NOT NULL
                )
                """
            )

            # Safe, non-destructive migration for databases created earlier.
            existing_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(reports)").fetchall()
            }
            if "submission_id" not in existing_cols:
                conn.execute("ALTER TABLE reports ADD COLUMN submission_id TEXT")
            if "image_hash" not in existing_cols:
                conn.execute("ALTER TABLE reports ADD COLUMN image_hash TEXT NOT NULL DEFAULT ''")
            if "evidence_image_path" not in existing_cols:
                conn.execute("ALTER TABLE reports ADD COLUMN evidence_image_path TEXT NOT NULL DEFAULT ''")

            # Enforce uniqueness for non-null submission IDs at the database level.
            conn.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_reports_submission_id
                ON reports (submission_id)
                WHERE submission_id IS NOT NULL
                """
            )
            conn.commit()

    def _row_to_report(self, row: sqlite3.Row) -> CivicReport:
        keys = row.keys()
        return CivicReport(
            id=row["id"],
            report_code=row["report_code"],
            submission_id=row["submission_id"] if "submission_id" in keys else None,
            status=row["status"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            image_filename=row["image_filename"],
            image_hash=row["image_hash"] if "image_hash" in keys else "",
            evidence_image_path=row["evidence_image_path"] if "evidence_image_path" in keys else "",
            user_description=row["user_description"],
            analysis=CivicIssueAnalysis.model_validate_json(row["analysis_json"]),
            location=LocationDetails.model_validate_json(row["location_json"]),
            complaint=StructuredComplaint.model_validate_json(row["complaint_json"]),
        )

    def get_by_submission_id(self, submission_id: str) -> Optional[CivicReport]:
        """Fetch an existing report by its idempotency submission ID."""
        if not submission_id or not submission_id.strip():
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM reports WHERE submission_id = ?",
                (submission_id.strip(),),
            ).fetchone()
        return self._row_to_report(row) if row else None

    def find_duplicate_reports(
        self,
        analysis: CivicIssueAnalysis,
        location: LocationDetails,
        *,
        user_description: str = "",
        image_hash: str = "",
        distance_threshold_m: float = DEFAULT_DUPLICATE_DISTANCE_METERS,
        similarity_threshold: float = DEFAULT_DESCRIPTION_SIMILARITY,
    ) -> list[CivicReport]:
        """Find existing reports that are likely duplicates of a candidate report.

        Matches when the issue category is the same AND either:
        - The exact same uploaded image hash was already submitted, OR
        - The GPS location is within `distance_threshold_m` AND the normalized
          descriptions have similarity >= `similarity_threshold`.
        """
        target_category = analysis.issue_category.strip().lower()
        clean_hash = (image_hash or "").strip()

        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM reports WHERE LOWER(issue_category) = ? ORDER BY id DESC",
                (target_category,),
            ).fetchall()

        matches: list[CivicReport] = []
        for row in rows:
            candidate = self._row_to_report(row)

            # Exact same image hash for the same category.
            if clean_hash and candidate.image_hash and candidate.image_hash == clean_hash:
                matches.append(candidate)
                continue

            # Nearby location + similar normalized description.
            distance = haversine_distance_meters(
                location.latitude,
                location.longitude,
                candidate.location.latitude,
                candidate.location.longitude,
            )
            if distance <= distance_threshold_m:
                sim = description_similarity(user_description, candidate.user_description)
                if sim >= similarity_threshold:
                    matches.append(candidate)

        return matches

    def create_report(
        self,
        analysis: CivicIssueAnalysis,
        location: LocationDetails,
        complaint: StructuredComplaint,
        *,
        image_filename: str = "",
        image_hash: str = "",
        evidence_image_path: str = "",
        user_description: str = "",
        submission_id: Optional[str] = None,
        status: ReportStatus = "Submitted",
    ) -> CivicReport:
        """Persist a new civic report idempotently and return the saved record.

        If `submission_id` already exists in the database, the existing report
        is returned instead of inserting a duplicate row.
        """
        if status not in REPORT_STATUSES:
            raise ValueError(f"Invalid status '{status}'. Must be one of {REPORT_STATUSES}.")

        clean_submission_id = submission_id.strip() if submission_id else None
        if clean_submission_id:
            existing = self.get_by_submission_id(clean_submission_id)
            if existing is not None:
                return existing

        now = _utc_now_iso()
        report_code = _generate_report_code()
        clean_description = user_description.strip()
        clean_hash = (image_hash or "").strip()

        try:
            with self._connect() as conn:
                cursor = conn.execute(
                    """
                    INSERT INTO reports (
                        report_code, submission_id, status, created_at, updated_at,
                        image_filename, image_hash, evidence_image_path, user_description, issue_category,
                        estimated_severity, latitude, longitude, address,
                        analysis_json, location_json, complaint_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        report_code,
                        clean_submission_id,
                        status,
                        now,
                        now,
                        image_filename,
                        clean_hash,
                        evidence_image_path,
                        clean_description,
                        analysis.issue_category,
                        analysis.estimated_severity,
                        location.latitude,
                        location.longitude,
                        location.address.strip(),
                        json.dumps(analysis.model_dump()),
                        json.dumps(location.model_dump()),
                        json.dumps(complaint.model_dump()),
                    ),
                )
                conn.commit()
                report_id = cursor.lastrowid
        except sqlite3.IntegrityError:
            # Handle rare concurrent double-submit race on the unique submission_id index.
            if clean_submission_id:
                existing = self.get_by_submission_id(clean_submission_id)
                if existing is not None:
                    return existing
            raise

        return CivicReport(
            id=report_id,
            report_code=report_code,
            submission_id=clean_submission_id,
            status=status,
            created_at=now,
            updated_at=now,
            image_filename=image_filename,
            image_hash=clean_hash,
            evidence_image_path=evidence_image_path,
            user_description=clean_description,
            analysis=analysis,
            location=location,
            complaint=complaint,
        )

    def list_reports(
        self,
        *,
        status_filter: Optional[str] = None,
        category_filter: Optional[str] = None,
    ) -> list[CivicReport]:
        """Return saved reports ordered from newest to oldest."""
        clauses: list[str] = []
        params: list[str] = []

        if status_filter and status_filter != "All":
            clauses.append("status = ?")
            params.append(status_filter)
        if category_filter and category_filter != "All":
            clauses.append("issue_category = ?")
            params.append(category_filter.lower())

        query = "SELECT * FROM reports"
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY id DESC"

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_report(r) for r in rows]

    def get_report(self, report_id: int) -> Optional[CivicReport]:
        """Fetch a single report by database ID."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM reports WHERE id = ?", (report_id,)).fetchone()
        return self._row_to_report(row) if row else None

    def update_status(self, report_id: int, new_status: ReportStatus) -> bool:
        """Update the workflow status of an existing report."""
        if new_status not in REPORT_STATUSES:
            raise ValueError(f"Invalid status '{new_status}'. Must be one of {REPORT_STATUSES}.")

        with self._connect() as conn:
            cursor = conn.execute(
                "UPDATE reports SET status = ?, updated_at = ? WHERE id = ?",
                (new_status, _utc_now_iso(), report_id),
            )
            conn.commit()
            return cursor.rowcount > 0

    def delete_report(self, report_id: int) -> bool:
        """Delete a report by ID."""
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM reports WHERE id = ?", (report_id,))
            conn.commit()
            return cursor.rowcount > 0

    def get_summary_stats(self) -> Dict[str, int]:
        """Return dashboard summary counts across all saved reports."""
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM reports").fetchone()[0]
            rows = conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM reports GROUP BY status"
            ).fetchall()
            high_sev = conn.execute(
                "SELECT COUNT(*) FROM reports WHERE estimated_severity = 'High'"
            ).fetchone()[0]

        by_status = {row["status"]: row["cnt"] for row in rows}
        return {
            "total": total,
            "submitted": by_status.get("Submitted", 0),
            "in_review": by_status.get("In Review", 0),
            "resolved": by_status.get("Resolved", 0),
            "high_severity": high_sev,
        }
