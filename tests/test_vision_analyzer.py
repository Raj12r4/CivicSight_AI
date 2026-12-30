"""Unit tests for the Phase 2 Gemini Vision analysis module.

Uses mocked Gemini client responses so tests run fast, offline, and without
needing a real API key.
"""

import io
import json
import os
import unittest
from unittest.mock import MagicMock, patch

from PIL import Image

from src.vision.analyzer import (
    CivicIssueAnalysis,
    InvalidImageError,
    InvalidResponseError,
    MissingAPIKeyError,
    ServiceUnavailableError,
    VisionAnalysisError,
    analyze_civic_image,
    build_prompt,
    format_user_friendly_error,
    is_retryable_error,
    parse_analysis_response,
    prepare_image_bytes,
)


def _make_image_bytes(fmt: str = "PNG", size=(32, 32), mode: str = "RGB") -> bytes:
    """Helper to create an in-memory image for testing."""
    buf = io.BytesIO()
    Image.new(mode, size, color="gray").save(buf, format=fmt)
    return buf.getvalue()


def _valid_payload(estimated_count=2) -> dict:
    return {
        "issue_category": "pothole",
        "visible_observations": [
            "Irregular depression visible in asphalt surface",
            "Loose gravel scattered around the edges",
        ],
        "estimated_issue_count": estimated_count,
        "estimated_severity": "Medium",
        "safety_concerns": [
            "Risk of tire damage or swerving for two-wheelers",
        ],
        "limitations_and_uncertainty": [
            "Exact depth and dimensions cannot be measured from a single photo",
            "Real-world location cannot be verified from the image alone",
        ],
    }


class TestPromptAndImageHelpers(unittest.TestCase):
    def test_build_prompt_includes_description_and_honesty_rules(self):
        prompt = build_prompt("Deep pothole near bus stop")
        self.assertIn("Deep pothole near bus stop", prompt)
        self.assertIn("NEVER claim", prompt)
        self.assertIn("geographical location", prompt)

    def test_build_prompt_handles_empty_description(self):
        prompt = build_prompt("   ")
        self.assertIn("No user description provided", prompt)

    def test_prepare_image_bytes_valid_png_and_jpeg(self):
        png_bytes, png_mime = prepare_image_bytes(_make_image_bytes("PNG"))
        self.assertTrue(len(png_bytes) > 0)
        self.assertEqual(png_mime, "image/png")

        jpg_bytes, jpg_mime = prepare_image_bytes(_make_image_bytes("JPEG"))
        self.assertTrue(len(jpg_bytes) > 0)
        self.assertEqual(jpg_mime, "image/jpeg")

    def test_prepare_image_bytes_rejects_corrupted_data(self):
        with self.assertRaises(InvalidImageError):
            prepare_image_bytes(b"not-a-real-image")

    def test_prepare_image_bytes_rejects_unsupported_format(self):
        bmp_bytes = _make_image_bytes("BMP")
        with self.assertRaises(InvalidImageError):
            prepare_image_bytes(bmp_bytes)

    def test_prepare_image_bytes_supports_webp_heif_heic_mpo(self):
        import pillow_heif

        pillow_heif.register_heif_opener()

        # WEBP
        webp_bytes, webp_mime = prepare_image_bytes(_make_image_bytes("WEBP"))
        self.assertTrue(len(webp_bytes) > 0)
        self.assertEqual(webp_mime, "image/webp")

        # HEIF / HEIC encoded via pillow-heif
        heif_buf = io.BytesIO()
        Image.new("RGB", (32, 32), color="navy").save(heif_buf, format="HEIF")
        heif_data = heif_buf.getvalue()
        out_bytes, out_mime = prepare_image_bytes(heif_data)
        self.assertTrue(len(out_bytes) > 0)
        self.assertEqual(out_mime, "image/jpeg")

        # MPO (multi-picture container saved using Pillow's MPO format)
        mpo_buf = io.BytesIO()
        frame1 = Image.new("RGB", (32, 32), color="red")
        frame2 = Image.new("RGB", (32, 32), color="blue")
        frame1.save(mpo_buf, format="MPO", save_all=True, append_images=[frame2])
        mpo_out, mpo_mime = prepare_image_bytes(mpo_buf.getvalue())
        self.assertTrue(len(mpo_out) > 0)
        self.assertEqual(mpo_mime, "image/jpeg")

    def test_prepare_image_bytes_handles_rgba_and_exif_orientation(self):
        # RGBA PNG passed cleanly
        rgba_bytes, rgba_mime = prepare_image_bytes(_make_image_bytes("PNG", mode="RGBA"))
        self.assertTrue(len(rgba_bytes) > 0)
        self.assertEqual(rgba_mime, "image/png")

        # JPEG with EXIF Orientation=6 (90 deg CW) should transpose dimensions (40x20 -> 20x40)
        img = Image.new("RGB", (40, 20), color="green")
        exif = img.getexif()
        exif[274] = 6  # Orientation tag
        buf = io.BytesIO()
        img.save(buf, format="JPEG", exif=exif)
        from src.vision.analyzer import open_and_normalize_image

        oriented, fmt = open_and_normalize_image(buf.getvalue())
        self.assertEqual(fmt, "JPEG")
        self.assertEqual(oriented.size, (20, 40))


class TestResponseParsing(unittest.TestCase):
    def test_parse_valid_json(self):
        result = parse_analysis_response(json.dumps(_valid_payload(estimated_count=1)))
        self.assertIsInstance(result, CivicIssueAnalysis)
        self.assertEqual(result.issue_category, "pothole")
        self.assertEqual(result.estimated_issue_count, 1)
        self.assertEqual(result.estimated_severity, "Medium")

    def test_parse_valid_json_with_null_count(self):
        result = parse_analysis_response(json.dumps(_valid_payload(estimated_count=None)))
        self.assertIsNone(result.estimated_issue_count)

    def test_parse_empty_response_raises(self):
        with self.assertRaises(InvalidResponseError):
            parse_analysis_response("   ")

    def test_parse_invalid_category_raises(self):
        bad = _valid_payload()
        bad["issue_category"] = "flooded basement"
        with self.assertRaises(InvalidResponseError):
            parse_analysis_response(json.dumps(bad))

    def test_parse_malformed_json_raises(self):
        with self.assertRaises(InvalidResponseError):
            parse_analysis_response("{not valid json")

    def test_all_10_predefined_categories_and_custom_issue_label(self):
        categories = [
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
        ]
        for cat in categories:
            payload = _valid_payload()
            payload["issue_category"] = cat
            result = parse_analysis_response(json.dumps(payload))
            self.assertEqual(result.issue_category, cat)
            self.assertIsNone(result.custom_issue_label)

        custom_payload = _valid_payload()
        custom_payload["issue_category"] = "other"
        custom_payload["custom_issue_label"] = "Exposed Electrical Wiring"
        custom_result = parse_analysis_response(json.dumps(custom_payload))
        self.assertEqual(custom_result.issue_category, "other")
        self.assertEqual(custom_result.custom_issue_label, "Exposed Electrical Wiring")

    def test_prompt_includes_category_hint_and_new_categories(self):
        prompt = build_prompt("Branch blocking left lane", category_hint="Fallen Trees")
        self.assertIn("Fallen Trees", prompt)
        self.assertIn("blocked drainage", prompt)
        self.assertIn("overflowing manhole", prompt)
        self.assertIn("damaged traffic signs", prompt)


class TestAnalyzeCivicImage(unittest.TestCase):
    def test_analyze_success_with_mock_client(self):
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.text = json.dumps(_valid_payload(estimated_count=2))
        mock_client.models.generate_content.return_value = mock_response

        result = analyze_civic_image(
            _make_image_bytes("PNG"),
            description="Two potholes on main road",
            model="gemini-3.8-flash",
            client=mock_client,
        )

        self.assertEqual(result.issue_category, "pothole")
        self.assertEqual(result.estimated_issue_count, 2)
        self.assertEqual(result.estimated_severity, "Medium")
        mock_client.models.generate_content.assert_called_once()
        call_kwargs = mock_client.models.generate_content.call_args.kwargs
        self.assertEqual(call_kwargs["model"], "gemini-3.8-flash")
        self.assertEqual(call_kwargs["config"].response_mime_type, "application/json")

    def test_missing_api_key_raises_clean_error(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
            with self.assertRaises(MissingAPIKeyError):
                analyze_civic_image(_make_image_bytes("PNG"), description="test")

    def test_placeholder_api_key_raises_clean_error(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "your_gemini_api_key_here"}, clear=False):
            with self.assertRaises(MissingAPIKeyError):
                analyze_civic_image(_make_image_bytes("PNG"), description="test")

    def test_api_error_is_wrapped_and_redacts_key(self):
        fake_key = "SUPER_SECRET_TEST_KEY_12345"
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = RuntimeError(
            f"Auth failed with key {fake_key}"
        )

        with patch("google.genai.Client", return_value=mock_client):
            with patch.dict(os.environ, {"GEMINI_API_KEY": fake_key}, clear=False):
                with self.assertRaises(VisionAnalysisError) as ctx:
                    analyze_civic_image(
                        _make_image_bytes("PNG"),
                        description="test",
                        sleep_fn=lambda _: None,
                    )

        self.assertNotIn(fake_key, str(ctx.exception))
        self.assertIn("[REDACTED]", str(ctx.exception))


class _FakeAPIError(Exception):
    def __init__(self, message: str, code: int):
        super().__init__(message)
        self.code = code


class TestRetryAndFallback(unittest.TestCase):
    def test_is_retryable_error_detects_503_504_429_500_and_timeout(self):
        self.assertTrue(is_retryable_error(_FakeAPIError("UNAVAILABLE", 503)))
        self.assertTrue(is_retryable_error(_FakeAPIError("DEADLINE_EXCEEDED", 504)))
        self.assertTrue(is_retryable_error(_FakeAPIError("RESOURCE_EXHAUSTED", 429)))
        self.assertTrue(is_retryable_error(_FakeAPIError("INTERNAL", 500)))
        self.assertTrue(is_retryable_error(TimeoutError("request timed out")))
        self.assertFalse(is_retryable_error(_FakeAPIError("BAD REQUEST", 400)))
        self.assertFalse(is_retryable_error(_FakeAPIError("FORBIDDEN", 403)))

    def test_retries_with_exponential_backoff_and_switches_to_fallback(self):
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.text = json.dumps(_valid_payload(estimated_count=1))
        mock_client.models.generate_content.side_effect = [
            _FakeAPIError("503 UNAVAILABLE", 503),
            _FakeAPIError("429 RESOURCE_EXHAUSTED", 429),
            mock_response,
        ]
        sleep_calls = []

        result = analyze_civic_image(
            _make_image_bytes("PNG"),
            description="pothole",
            model="gemini-3.8-flash",
            fallback_model="gemini-3.5-flash-lite",
            max_retries=3,
            retry_base_delay=1.0,
            client=mock_client,
            sleep_fn=sleep_calls.append,
        )

        self.assertEqual(result.issue_category, "pothole")
        models_called = [
            c.kwargs["model"]
            for c in mock_client.models.generate_content.call_args_list
        ]
        self.assertEqual(
            models_called,
            [
                "gemini-3.8-flash",
                "gemini-3.5-flash-lite",
                "gemini-3.5-flash-lite",
            ],
        )
        self.assertEqual(sleep_calls, [1.0, 2.0])

    def test_falls_back_immediately_on_504_timeout(self):
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.text = json.dumps(_valid_payload(estimated_count=2))
        mock_client.models.generate_content.side_effect = [
            _FakeAPIError("504 DEADLINE_EXCEEDED", 504),
            mock_response,
        ]
        sleep_calls = []

        result = analyze_civic_image(
            _make_image_bytes("PNG"),
            description="garbage pile",
            model="gemini-3.8-flash",
            fallback_model="gemini-3.5-flash-lite",
            max_retries=3,
            retry_base_delay=0.5,
            client=mock_client,
            sleep_fn=sleep_calls.append,
        )

        self.assertEqual(result.estimated_issue_count, 2)
        models_called = [
            c.kwargs["model"]
            for c in mock_client.models.generate_content.call_args_list
        ]
        self.assertEqual(
            models_called,
            ["gemini-3.8-flash", "gemini-3.5-flash-lite"],
        )
        self.assertEqual(sleep_calls, [0.5])

    def test_raises_friendly_error_and_caps_at_3_total_attempts(self):
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = _FakeAPIError(
            "503 UNAVAILABLE: model overloaded", 503
        )

        with self.assertRaises(ServiceUnavailableError) as ctx:
            analyze_civic_image(
                _make_image_bytes("PNG"),
                description="road crack",
                model="gemini-3.8-flash",
                fallback_model="gemini-3.5-flash-lite",
                max_retries=3,
                retry_base_delay=1.0,
                client=mock_client,
                sleep_fn=lambda _: None,
            )

        self.assertEqual(mock_client.models.generate_content.call_count, 3)
        self.assertIn("503", str(ctx.exception))
        self.assertIn("high demand", str(ctx.exception).lower())
        self.assertNotIn("model overloaded", str(ctx.exception).lower())

    def test_client_is_configured_with_timeout_and_no_hidden_retries(self):
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.text = json.dumps(_valid_payload(estimated_count=1))
        mock_client.models.generate_content.return_value = mock_response

        with patch("google.genai.Client", return_value=mock_client) as mock_ctor:
            with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key-xyz"}, clear=False):
                analyze_civic_image(
                    _make_image_bytes("PNG"),
                    description="test",
                    timeout_seconds=12,
                )

        http_opts = mock_ctor.call_args.kwargs["http_options"]
        self.assertEqual(http_opts.timeout, 12000)
        self.assertEqual(http_opts.retry_options.attempts, 1)

    def test_non_retryable_error_fails_immediately_without_retries(self):
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = _FakeAPIError(
            "API key not valid", 403
        )
        sleep_calls = []

        with self.assertRaises(VisionAnalysisError) as ctx:
            analyze_civic_image(
                _make_image_bytes("PNG"),
                description="streetlight",
                model="gemini-3.8-flash",
                fallback_model="gemini-3.5-flash-lite",
                max_retries=3,
                client=mock_client,
                sleep_fn=sleep_calls.append,
            )

        self.assertEqual(mock_client.models.generate_content.call_count, 1)
        self.assertEqual(sleep_calls, [])
        self.assertIn("GEMINI_API_KEY", str(ctx.exception))

    def test_friendly_error_messages_do_not_expose_raw_api_text(self):
        msg = format_user_friendly_error(
            _FakeAPIError("INTERNAL raw stacktrace secret", 500)
        )
        self.assertIn("temporary internal error", msg.lower())
        self.assertIn("500", msg)
        self.assertNotIn("stacktrace", msg.lower())

        timeout_msg = format_user_friendly_error(
            _FakeAPIError("DEADLINE_EXCEEDED internal trace", 504)
        )
        self.assertIn("504", timeout_msg)
        self.assertIn("timed out", timeout_msg.lower())
        self.assertNotIn("internal trace", timeout_msg.lower())


if __name__ == "__main__":
    unittest.main()
