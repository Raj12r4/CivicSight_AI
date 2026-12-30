"""Reports module: location details, structured complaints, and SQLite persistence."""

from src.reports.analytics import (
    build_category_distribution,
    build_recent_complaints_rows,
    build_severity_distribution,
    build_trend_series,
    compute_dashboard_metrics,
    deduplicate_reports,
    filter_reports,
    get_mappable_reports,
    parse_report_datetime,
)
from src.reports.complaint_generator import (
    ConsistencyCheck,
    format_complaint_text,
    generate_structured_complaint,
    validate_complaint_consistency,
)
from src.reports.geocoding import (
    GEOLOCATION_JS,
    parse_geolocation_result,
    reverse_geocode,
)
from src.reports.models import (
    CivicReport,
    LocationDetails,
    ReportStatus,
    StructuredComplaint,
)
from src.reports.pdf_exporter import generate_complaint_pdf
from src.reports.storage import (
    DEFAULT_DESCRIPTION_SIMILARITY,
    DEFAULT_DUPLICATE_DISTANCE_METERS,
    ReportStore,
    compute_image_hash,
    description_similarity,
    generate_submission_id,
    haversine_distance_meters,
    normalize_description,
    save_evidence_image,
)

__all__ = [
    "CivicReport",
    "ConsistencyCheck",
    "DEFAULT_DESCRIPTION_SIMILARITY",
    "DEFAULT_DUPLICATE_DISTANCE_METERS",
    "GEOLOCATION_JS",
    "LocationDetails",
    "ReportStatus",
    "ReportStore",
    "StructuredComplaint",
    "build_category_distribution",
    "build_recent_complaints_rows",
    "build_severity_distribution",
    "build_trend_series",
    "compute_dashboard_metrics",
    "deduplicate_reports",
    "filter_reports",
    "get_mappable_reports",
    "parse_report_datetime",
    "compute_image_hash",
    "description_similarity",
    "format_complaint_text",
    "generate_complaint_pdf",
    "generate_structured_complaint",
    "generate_submission_id",
    "haversine_distance_meters",
    "normalize_description",
    "parse_geolocation_result",
    "reverse_geocode",
    "save_evidence_image",
    "validate_complaint_consistency",
]
