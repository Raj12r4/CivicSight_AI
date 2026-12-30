"""Pure analytics, filtering, and trend helpers for the Phase 8 Dashboard.

Operates exclusively on real `CivicReport` records loaded from SQLite.
Never generates fake records or invents missing geographic coordinates.
"""

from __future__ import annotations

from collections import Counter
from datetime import date, datetime, timezone
from typing import Dict, List, Optional, Sequence

from src.reports.models import CivicReport

SEVERITY_ORDER = ("High", "Medium", "Low")


def parse_report_datetime(raw_ts: str) -> Optional[datetime]:
    """Parse a report timestamp stored in UTC ISO-like string format."""
    if not raw_ts or not raw_ts.strip():
        return None
    cleaned = raw_ts.strip()
    for fmt in ("%Y-%m-%d %H:%M:%S UTC", "%Y-%m-%d %H:%M UTC", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(cleaned, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
    except ValueError:
        return None


def _display_category(report: CivicReport) -> str:
    analysis = report.analysis
    if (
        analysis.issue_category == "other"
        and analysis.custom_issue_label
        and analysis.custom_issue_label.strip()
    ):
        return f"Other ({analysis.custom_issue_label.strip()})"
    return analysis.issue_category.title()


def deduplicate_reports(reports: Sequence[CivicReport]) -> List[CivicReport]:
    """Ensure each saved report is counted at most once (by ID or report_code)."""
    seen = set()
    unique: List[CivicReport] = []
    for report in reports:
        key = report.id if report.id is not None else report.report_code
        if key in seen:
            continue
        seen.add(key)
        unique.append(report)
    return unique


def filter_reports(
    reports: Sequence[CivicReport],
    *,
    status_filter: str = "All",
    category_filter: str = "All",
    severity_filter: str = "All",
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
) -> List[CivicReport]:
    """Filter saved reports by status, category, severity, and creation date range."""
    unique = deduplicate_reports(reports)
    filtered: List[CivicReport] = []

    for report in unique:
        if status_filter and status_filter != "All" and report.status != status_filter:
            continue
        if (
            category_filter
            and category_filter != "All"
            and report.analysis.issue_category.lower() != category_filter.lower()
        ):
            continue
        if (
            severity_filter
            and severity_filter != "All"
            and report.analysis.estimated_severity != severity_filter
        ):
            continue

        if start_date is not None or end_date is not None:
            dt = parse_report_datetime(report.created_at)
            if dt is None:
                continue
            report_day = dt.date()
            if start_date is not None and report_day < start_date:
                continue
            if end_date is not None and report_day > end_date:
                continue

        filtered.append(report)

    return filtered


def compute_dashboard_metrics(reports: Sequence[CivicReport]) -> Dict[str, int]:
    """Compute real KPI counts from the supplied list of unique CivicReports."""
    unique = deduplicate_reports(reports)
    status_counts = Counter(r.status for r in unique)
    severity_counts = Counter(r.analysis.estimated_severity for r in unique)

    submitted = status_counts.get("Submitted", 0)
    in_review = status_counts.get("In Review", 0)
    resolved = status_counts.get("Resolved", 0)

    return {
        "total": len(unique),
        "resolved": resolved,
        "pending": submitted + in_review,
        "submitted": submitted,
        "in_review": in_review,
        "high": severity_counts.get("High", 0),
        "medium": severity_counts.get("Medium", 0),
        "low": severity_counts.get("Low", 0),
    }


def build_category_distribution(reports: Sequence[CivicReport]) -> List[Dict[str, object]]:
    """Return sorted [{'category': ..., 'count': ...}] rows across supplied reports."""
    unique = deduplicate_reports(reports)
    counts = Counter(_display_category(r) for r in unique)
    return [
        {"category": cat, "count": cnt}
        for cat, cnt in sorted(counts.items(), key=lambda x: (-x[1], x[0]))
    ]


def build_severity_distribution(reports: Sequence[CivicReport]) -> List[Dict[str, object]]:
    """Return severity counts in fixed High -> Medium -> Low order."""
    unique = deduplicate_reports(reports)
    counts = Counter(r.analysis.estimated_severity for r in unique)
    return [{"severity": sev, "count": counts.get(sev, 0)} for sev in SEVERITY_ORDER]


def build_trend_series(
    reports: Sequence[CivicReport],
    granularity: str = "Daily",
) -> List[Dict[str, object]]:
    """Aggregate report creation timestamps into Daily, Weekly, or Monthly buckets."""
    unique = deduplicate_reports(reports)
    counts: Counter[str] = Counter()

    for report in unique:
        dt = parse_report_datetime(report.created_at)
        if dt is None:
            continue
        if granularity == "Weekly":
            iso_year, iso_week, _ = dt.isocalendar()
            bucket = f"{iso_year}-W{iso_week:02d}"
        elif granularity == "Monthly":
            bucket = dt.strftime("%Y-%m")
        else:
            bucket = dt.strftime("%Y-%m-%d")
        counts[bucket] += 1

    return [{"period": period, "count": counts[period]} for period in sorted(counts.keys())]


def get_mappable_reports(reports: Sequence[CivicReport]) -> List[CivicReport]:
    """Return only reports that have valid, non-null numeric GPS coordinates."""
    unique = deduplicate_reports(reports)
    valid: List[CivicReport] = []
    for report in unique:
        loc = getattr(report, "location", None)
        if loc is None:
            continue
        lat = getattr(loc, "latitude", None)
        lon = getattr(loc, "longitude", None)
        if isinstance(lat, (int, float)) and isinstance(lon, (int, float)):
            if -90.0 <= float(lat) <= 90.0 and -180.0 <= float(lon) <= 180.0:
                valid.append(report)
    return valid


def build_recent_complaints_rows(
    reports: Sequence[CivicReport],
    limit: int = 10,
) -> List[Dict[str, str]]:
    """Build newest-first summary rows for the Recent Complaints table."""
    unique = deduplicate_reports(reports)
    ordered = sorted(
        unique,
        key=lambda r: (
            parse_report_datetime(r.created_at) or datetime.min.replace(tzinfo=timezone.utc),
            r.id or 0,
        ),
        reverse=True,
    )
    rows: List[Dict[str, str]] = []
    for report in ordered[:limit]:
        loc = report.location
        loc_text = loc.address.strip() if loc.address.strip() else f"{loc.latitude:.5f}, {loc.longitude:.5f}"
        rows.append(
            {
                "Complaint ID": report.complaint.complaint_id or report.report_code,
                "Issue Category": _display_category(report),
                "Complaint Title": report.complaint.subject,
                "Severity": report.analysis.estimated_severity,
                "Location": loc_text,
                "Submission Date": report.created_at,
                "Status": report.status,
            }
        )
    return rows
