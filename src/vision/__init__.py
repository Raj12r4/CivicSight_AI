"""Vision module: Gemini multimodal image analysis for CivicSight AI."""

from src.vision.analyzer import (
    CivicIssueAnalysis,
    HEIF_SUPPORT_AVAILABLE,
    InvalidImageError,
    InvalidResponseError,
    MissingAPIKeyError,
    ServiceUnavailableError,
    VisionAnalysisError,
    analyze_civic_image,
    build_prompt,
    format_user_friendly_error,
    is_retryable_error,
    open_and_normalize_image,
    parse_analysis_response,
    prepare_image_bytes,
)

__all__ = [
    "CivicIssueAnalysis",
    "HEIF_SUPPORT_AVAILABLE",
    "InvalidImageError",
    "InvalidResponseError",
    "MissingAPIKeyError",
    "ServiceUnavailableError",
    "VisionAnalysisError",
    "analyze_civic_image",
    "build_prompt",
    "format_user_friendly_error",
    "is_retryable_error",
    "open_and_normalize_image",
    "parse_analysis_response",
    "prepare_image_bytes",
]
