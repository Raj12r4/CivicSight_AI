"""Gemini Vision integration for analyzing civic issue photographs.

Uses the official Google Gen AI SDK (`google-genai`) with Pydantic structured
outputs so the UI always receives validated, predictable JSON data.

Includes:
- Strict per-request HTTP timeout via `types.HttpOptions`
- Disabled hidden SDK-level retries (`attempts=1`) for predictable timing
- Bounded retry logic (max 3 total attempts) with exponential backoff for
  temporary errors (503, 504, 429, 500, and timeouts)
- Automatic fallback to a secondary supported Gemini model
"""

from __future__ import annotations

import io
import os
import time
from typing import Any, Literal, Optional, Tuple

from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field, ValidationError

try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
    HEIF_SUPPORT_AVAILABLE = True
except ImportError:
    HEIF_SUPPORT_AVAILABLE = False

from app.config import (
    GEMINI_FALLBACK_MODEL,
    GEMINI_MAX_RETRIES,
    GEMINI_MODEL,
    GEMINI_REQUEST_TIMEOUT_SECONDS,
    GEMINI_RETRY_BASE_DELAY,
)

# Canonical civic issue categories (10 predefined + custom "other").
IssueCategory = Literal[
    "pothole",
    "garbage accumulation",
    "road damage",
    "broken streetlight",
    "blocked drainage",
    "water leakage",
    "damaged footpath",
    "overflowing manhole",
    "fallen trees",
    "damaged traffic signs",
    "other",
]

SeverityLevel = Literal["Low", "Medium", "High"]

SUPPORTED_PIL_FORMATS = {
    "JPEG": "image/jpeg",
    "JPG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
    "HEIF": "image/jpeg",
    "HEIC": "image/jpeg",
    "MPO": "image/jpeg",
}

# HTTP status codes considered temporary and safe to retry with backoff.
RETRYABLE_STATUS_CODES = {429, 500, 503, 504}

# Text markers used as a fallback when an exception does not expose `.code`.
RETRYABLE_ERROR_MARKERS = (
    "503",
    "unavailable",
    "high demand",
    "overloaded",
    "504",
    "deadline",
    "timeout",
    "timed out",
    "429",
    "resource_exhausted",
    "rate limit",
    "quota",
    "500",
    "internal error",
)

ANALYSIS_PROMPT_TEMPLATE = """\
You are CivicSight AI, an objective civic infrastructure visual analyst.

Analyze the attached photograph together with the user's description below.
Respond ONLY using the required JSON schema.

Rules you MUST follow:
1. Classify `issue_category` strictly as one of:
   - "pothole"
   - "garbage accumulation"
   - "road damage"
   - "broken streetlight"
   - "blocked drainage"
   - "water leakage"
   - "damaged footpath"
   - "overflowing manhole"
   - "fallen trees"
   - "damaged traffic signs"
   - "other"
2. If `issue_category` is "other", set `custom_issue_label` to a concise 2-5 word
   label naming the likely civic issue visible (e.g., "Exposed Electrical Wiring"
   or "Broken Bus Shelter"). Otherwise set `custom_issue_label` to null.
3. Base `visible_observations` strictly on what can actually be seen in the photo.
4. Set `estimated_issue_count` to an integer ONLY if individual issues can be
   reasonably counted in the image; otherwise set it to null.
5. Estimate `estimated_severity` as "Low", "Medium", or "High" based on visible
   extent, hazard potential, and disruption cues (for example: open/overflowing
   manholes, fallen trees blocking roads, exposed hazards, major water leaks, or
   missing critical traffic signs may warrant High severity if clearly visible).
6. List concrete `safety_concerns` for pedestrians, cyclists, or vehicles.
7. In `limitations_and_uncertainty`, clearly note visual limitations such as
   lighting, angle, blur, occlusion, or water filling. Always acknowledge when
   exact measurements or real-world location cannot be verified from a single
   ordinary photograph.
8. NEVER claim that you can verify the actual geographical location, street
   address, or exact physical dimensions from the image alone.

User-selected category hint (verify against the photo, do not blindly trust):
{category_hint}

User-provided description:
{user_description}
"""


class VisionAnalysisError(Exception):
    """Base exception for errors during Gemini vision analysis."""


class MissingAPIKeyError(VisionAnalysisError):
    """Raised when GEMINI_API_KEY is not configured."""


class InvalidImageError(VisionAnalysisError):
    """Raised when the input image cannot be decoded or has an unsupported format."""


class InvalidResponseError(VisionAnalysisError):
    """Raised when the model returns empty or malformed JSON."""


class ServiceUnavailableError(VisionAnalysisError):
    """Raised when Gemini remains temporarily unavailable or times out after retries."""


class CivicIssueAnalysis(BaseModel):
    """Structured JSON schema returned by Gemini image analysis."""

    issue_category: IssueCategory = Field(
        description="Primary civic issue category visible in the photograph."
    )
    custom_issue_label: Optional[str] = Field(
        default=None,
        description=(
            "Short suggested category label when issue_category is 'other'; "
            "otherwise null."
        ),
    )
    visible_observations: list[str] = Field(
        default_factory=list,
        description="Objective visual facts observed directly in the image.",
    )
    estimated_issue_count: Optional[int] = Field(
        default=None,
        ge=1,
        description=(
            "Count of distinct visible issues only when reasonably identifiable; "
            "otherwise null."
        ),
    )
    estimated_severity: SeverityLevel = Field(
        description="Estimated visual severity: Low, Medium, or High."
    )
    safety_concerns: list[str] = Field(
        default_factory=list,
        description="Potential public safety risks suggested by visible conditions.",
    )
    limitations_and_uncertainty: list[str] = Field(
        default_factory=list,
        description=(
            "Visual limitations, ambiguities, and reminders that exact location "
            "and measurements cannot be verified from a single photo."
        ),
    )


def _redact_secret(message: str, secret: str) -> str:
    """Ensure the API key never appears in error messages or logs."""
    if secret and secret in message:
        return message.replace(secret, "[REDACTED]")
    return message


def _extract_status_code(exc: Exception) -> Optional[int]:
    """Safely extract an HTTP status code from a Google Gen AI SDK exception."""
    for attr in ("code", "status_code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    return None


def is_retryable_error(exc: Exception) -> bool:
    """Return True if an exception represents a temporary 429, 500, 503, 504, or timeout error."""
    if isinstance(exc, TimeoutError):
        return True

    status_code = _extract_status_code(exc)
    if status_code in RETRYABLE_STATUS_CODES:
        return True

    message = str(exc).lower()
    return any(marker in message for marker in RETRYABLE_ERROR_MARKERS)


def format_user_friendly_error(exc: Exception, secret: str = "") -> str:
    """Convert a raw API exception into a safe, user-friendly message."""
    status_code = _extract_status_code(exc)
    message = str(exc).lower()

    if (
        isinstance(exc, TimeoutError)
        or status_code == 504
        or "504" in message
        or "deadline" in message
        or "timeout" in message
        or "timed out" in message
    ):
        return (
            "The AI vision request timed out (HTTP 504 / Deadline Exceeded). "
            "The Gemini model took too long to respond. Please try again."
        )
    if status_code == 503 or "503" in message or "unavailable" in message or "high demand" in message:
        return (
            "The AI vision service is temporarily unavailable due to high demand (HTTP 503). "
            "Please wait a moment and try again."
        )
    if status_code == 429 or "429" in message or "rate limit" in message or "resource_exhausted" in message:
        return (
            "Too many requests were sent to the AI service (HTTP 429 rate limit reached). "
            "Please wait a moment and try again."
        )
    if status_code == 500 or "500" in message or "internal" in message:
        return (
            "The AI vision service encountered a temporary internal error (HTTP 500). "
            "Please try again shortly."
        )
    if status_code in {401, 403} or "api key" in message or "permission" in message or "unauthenticated" in message:
        return (
            "Authentication failed. Please check that your GEMINI_API_KEY in .env "
            "is valid and has access to the Gemini API."
        )
    if status_code == 404 or "not found" in message:
        return (
            "The configured Gemini model could not be found or is not available "
            "for your API key. Please check GEMINI_MODEL in your .env file."
        )

    redacted = _redact_secret(str(exc), secret)
    if redacted and len(redacted) <= 120:
        return f"Unable to complete AI analysis right now. ({redacted})"
    return "Unable to complete AI analysis right now. Please try again later."


def open_and_normalize_image(image_source: Any) -> Tuple[Image.Image, str]:
    """Decode an image (including HEIF, HEIC, and MPO), apply EXIF orientation,
    and return `(pil_image, detected_format)`.

    Validates actual image content rather than trusting the filename extension.
    For multi-picture MPO containers, selects the primary frame (index 0).
    """
    try:
        if isinstance(image_source, Image.Image):
            pil_image = image_source
            img_format = (pil_image.format or "PNG").upper()
        elif isinstance(image_source, (bytes, bytearray)):
            pil_image = Image.open(io.BytesIO(image_source))
            img_format = (pil_image.format or "").upper()
        else:
            if hasattr(image_source, "seek"):
                image_source.seek(0)
            pil_image = Image.open(image_source)
            img_format = (pil_image.format or "").upper()
            if hasattr(image_source, "seek"):
                image_source.seek(0)
    except UnidentifiedImageError as exc:
        raise InvalidImageError(
            "The uploaded file is not a valid image. Please upload a JPG, JPEG, "
            "PNG, WEBP, HEIF, HEIC, or MPO file."
        ) from exc
    except Exception as exc:
        raise InvalidImageError(
            "Could not read the uploaded image. Please try another file."
        ) from exc

    if img_format not in SUPPORTED_PIL_FORMATS:
        raise InvalidImageError(
            f"Unsupported image format '{img_format or 'Unknown'}'. "
            "Supported formats are JPEG, PNG, WEBP, HEIF, HEIC, and MPO."
        )

    # For multi-picture containers (e.g., MPO), explicitly select the primary frame.
    if img_format == "MPO" or getattr(pil_image, "n_frames", 1) > 1:
        try:
            pil_image.seek(0)
        except Exception:
            pass

    # Force full pixel decoding before EXIF transpose so corrupt streams fail cleanly.
    try:
        pil_image.load()
        oriented = ImageOps.exif_transpose(pil_image)
    except Exception as exc:
        raise InvalidImageError(
            "The uploaded image appears corrupted or incomplete and could not be decoded."
        ) from exc

    return oriented, img_format


def _to_rgb_for_jpeg(pil_image: Image.Image) -> Image.Image:
    """Convert any color mode (including RGBA/LA/P transparency) cleanly to RGB."""
    if pil_image.mode == "RGB":
        return pil_image
    if pil_image.mode in ("RGBA", "LA") or (
        pil_image.mode == "P" and "transparency" in pil_image.info
    ):
        rgba = pil_image.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.split()[-1])
        return background
    return pil_image.convert("RGB")


def prepare_image_bytes(image_source: Any) -> Tuple[bytes, str]:
    """Validate and convert an uploaded image into Gemini-compatible `(bytes, mime_type)`.

    Accepts JPEG, PNG, WEBP, HEIF, HEIC, and MPO. HEIF, HEIC, and MPO are
    converted to high-quality JPEG (`quality=95`) for broad API compatibility
    while preserving EXIF orientation.
    """
    pil_image, img_format = open_and_normalize_image(image_source)
    mime_type = SUPPORTED_PIL_FORMATS[img_format]
    save_format = "JPEG" if mime_type == "image/jpeg" else img_format

    buffer = io.BytesIO()
    if save_format == "JPEG":
        _to_rgb_for_jpeg(pil_image).save(buffer, format="JPEG", quality=95)
    elif save_format == "PNG":
        image_to_save = (
            pil_image if pil_image.mode in ("RGB", "RGBA", "L", "LA") else pil_image.convert("RGBA")
        )
        image_to_save.save(buffer, format="PNG")
    else:
        image_to_save = (
            pil_image if pil_image.mode in ("RGB", "RGBA") else pil_image.convert("RGB")
        )
        image_to_save.save(buffer, format="WEBP", quality=95)

    return buffer.getvalue(), mime_type


def build_prompt(description: str = "", category_hint: str = "") -> str:
    """Construct the multimodal analysis prompt with description and optional hint."""
    cleaned_desc = description.strip() or "(No user description provided.)"
    cleaned_hint = category_hint.strip() or "(Auto-detect from image and description.)"
    return ANALYSIS_PROMPT_TEMPLATE.format(
        user_description=cleaned_desc,
        category_hint=cleaned_hint,
    )


def parse_analysis_response(raw_text: Optional[str]) -> CivicIssueAnalysis:
    """Validate the raw JSON text returned by Gemini against CivicIssueAnalysis."""
    if not raw_text or not raw_text.strip():
        raise InvalidResponseError(
            "The AI service returned an empty response. Please try again."
        )

    try:
        return CivicIssueAnalysis.model_validate_json(raw_text)
    except ValidationError as exc:
        raise InvalidResponseError(
            "The AI service returned an unexpected response format. Please try again."
        ) from exc


def _resolve_api_key(explicit_key: Optional[str] = None) -> str:
    """Load GEMINI_API_KEY from an explicit argument, environment, or Streamlit secrets."""
    key = (explicit_key if explicit_key is not None else os.getenv("GEMINI_API_KEY", "")).strip()
    if (not key or key == "your_gemini_api_key_here") and explicit_key is None:
        try:
            import streamlit as st

            secret_val = st.secrets.get("GEMINI_API_KEY", "")
            if isinstance(secret_val, str):
                key = secret_val.strip()
        except Exception:
            pass
    if not key or key == "your_gemini_api_key_here":
        raise MissingAPIKeyError(
            "GEMINI_API_KEY is not configured. Copy .env.example to .env (or "
            "configure Streamlit secrets) and add your Gemini API key before running AI analysis."
        )
    return key


def _build_attempt_plan(
    primary: str,
    fallback: Optional[str],
    max_attempts: int,
) -> list[str]:
    """Build a bounded sequence of models to try across at most `max_attempts`.

    Example with primary='gemini-3.8-flash', fallback='gemini-3.5-flash-lite',
    max_attempts=3:
        ['gemini-3.8-flash', 'gemini-3.5-flash-lite', 'gemini-3.5-flash-lite']
    This switches quickly to the fallback model on the first failure/timeout
    instead of blocking the user on repeated slow attempts against an overloaded model.
    """
    primary_clean = primary.strip()
    fallback_clean = (fallback or "").strip()

    if not fallback_clean or fallback_clean == primary_clean:
        return [primary_clean] * max_attempts

    plan = [primary_clean]
    while len(plan) < max_attempts:
        plan.append(fallback_clean)
    return plan


def analyze_civic_image(
    image_source: Any,
    description: str = "",
    *,
    category_hint: str = "",
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    fallback_model: Optional[str] = None,
    max_retries: int = GEMINI_MAX_RETRIES,
    retry_base_delay: float = GEMINI_RETRY_BASE_DELAY,
    timeout_seconds: float = GEMINI_REQUEST_TIMEOUT_SECONDS,
    client: Any = None,
    sleep_fn: Any = time.sleep,
) -> CivicIssueAnalysis:
    """Analyze a civic issue image and description using Gemini Vision.

    Applies a strict per-request timeout, disables hidden SDK retries, and runs
    at most `max_retries` total attempts with exponential backoff—switching to
    `fallback_model` immediately after a temporary error (503, 504, 429, 500,
    or timeout) on the primary model.
    """
    image_bytes, mime_type = prepare_image_bytes(image_source)
    selected_primary = (model or GEMINI_MODEL).strip()
    selected_fallback = (
        GEMINI_FALLBACK_MODEL if fallback_model is None else fallback_model
    )
    max_attempts = max(1, int(max_retries))
    attempt_plan = _build_attempt_plan(selected_primary, selected_fallback, max_attempts)
    prompt = build_prompt(description, category_hint=category_hint)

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
        response_schema=CivicIssueAnalysis,
        temperature=0.2,
    )
    image_part = types.Part.from_bytes(data=image_bytes, mime_type=mime_type)

    last_error: Optional[Exception] = None
    last_model: str = selected_primary

    for attempt_idx, model_name in enumerate(attempt_plan, start=1):
        last_model = model_name
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=[prompt, image_part],
                config=config,
            )
            return parse_analysis_response(getattr(response, "text", None))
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
        else "The AI vision service is temporarily unavailable."
    )
    raise ServiceUnavailableError(
        f"{friendly} (Stopped after {len(attempt_plan)} attempts; last model tried: {last_model}.)"
    ) from last_error
