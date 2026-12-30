"""Unit tests for Phase 3 report models, complaint generator, and SQLite store."""

import tempfile
import unittest
from pathlib import Path

from unittest.mock import MagicMock

from src.reports import (
    LocationDetails,
    ReportStore,
    compute_image_hash,
    format_complaint_text,
    generate_structured_complaint,
    generate_submission_id,
    parse_geolocation_result,
    reverse_geocode,
)
from src.vision import CivicIssueAnalysis


def _sample_analysis(category="pothole", severity="High") -> CivicIssueAnalysis:
    return CivicIssueAnalysis(
        issue_category=category,
        visible_observations=["Deep circular depression visible in asphalt lane"],
        estimated_issue_count=1,
        estimated_severity=severity,
        safety_concerns=["High risk of wheel damage or sudden braking"],
        limitations_and_uncertainty=["Depth cannot be measured from a single photo"],
    )


def _sample_location() -> LocationDetails:
    return LocationDetails(
        latitude=19.07609,
        longitude=72.877426,
        address="Near Dadar Bus Stop, MG Road",
    )


class TestComplaintGenerator(unittest.TestCase):
    def test_generate_structured_complaint_maps_department_and_disclaimers(self):
        complaint = generate_structured_complaint(
            analysis=_sample_analysis("pothole", "High"),
            location=_sample_location(),
            user_description="Water-filled pothole slowing traffic",
        )

        self.assertEqual(complaint.department, "Roads & Public Works Department")
        self.assertIn("[High Severity] Pothole Report", complaint.subject)
        self.assertIn("Near Dadar Bus Stop", complaint.location_summary)
        self.assertAlmostEqual(complaint.latitude, 19.07609)
        self.assertAlmostEqual(complaint.longitude, 72.877426)
        self.assertTrue(
            any("NOT verified by AI" in note for note in complaint.limitations_and_disclaimers)
        )

    def test_department_routing_for_other_categories(self):
        cases = {
            "garbage accumulation": "Sanitation",
            "broken streetlight": "Street Lighting",
            "blocked drainage": "Stormwater Drainage",
            "overflowing manhole": "Stormwater Drainage",
            "water leakage": "Water Supply",
            "damaged footpath": "Roads & Public Works",
            "fallen trees": "Urban Forestry",
            "damaged traffic signs": "Traffic Engineering",
        }
        for category, expected_dept in cases.items():
            comp = generate_structured_complaint(
                _sample_analysis(category, "Medium"),
                _sample_location(),
            )
            self.assertIn(expected_dept, comp.department)

    def test_custom_issue_label_included_in_complaint(self):
        custom = CivicIssueAnalysis(
            issue_category="other",
            custom_issue_label="Broken Bus Shelter",
            visible_observations=["Shattered glass panel on bus stop shelter"],
            estimated_severity="High",
            safety_concerns=["Glass hazard for waiting commuters"],
            limitations_and_uncertainty=["Exact glass thickness unknown"],
        )
        comp = generate_structured_complaint(custom, _sample_location(), "Urgent repair")
        self.assertIn("Other (Broken Bus Shelter)", comp.issue_category)
        self.assertIn("Broken Bus Shelter", comp.subject)

    def test_format_complaint_text_contains_reference_and_sections(self):
        complaint = generate_structured_complaint(
            _sample_analysis(), _sample_location(), "Urgent repair needed"
        )
        text = format_complaint_text(complaint, report_code="CS-20261226-ABC123")
        self.assertIn("CS-20261226-ABC123", text)
        self.assertIn("CITIZEN-PROVIDED DESCRIPTION", text)
        self.assertIn("AI VISUAL OBSERVATIONS", text)
        self.assertIn("RECOMMENDED CORRECTIVE ACTION", text)
        self.assertIn("MUNICIPAL GUIDELINE REFERENCES", text)
        self.assertIn("LIMITATIONS & DISCLAIMERS", text)


class TestReportStore(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "test_reports.db"
        self.store = ReportStore(self.db_path)

    def tearDown(self):
        self._tmp.cleanup()

    def test_create_list_filter_update_delete_and_stats(self):
        analysis_1 = _sample_analysis("pothole", "High")
        loc_1 = _sample_location()
        comp_1 = generate_structured_complaint(analysis_1, loc_1, "First report")
        saved_1 = self.store.create_report(
            analysis_1, loc_1, comp_1, image_filename="pothole.jpg", user_description="First report"
        )

        analysis_2 = _sample_analysis("garbage accumulation", "Low")
        loc_2 = LocationDetails(latitude=19.1, longitude=72.9, address="Sector 5 Market")
        comp_2 = generate_structured_complaint(analysis_2, loc_2, "Overflowing bin")
        saved_2 = self.store.create_report(
            analysis_2, loc_2, comp_2, image_filename="garbage.png", user_description="Overflowing bin"
        )

        all_reports = self.store.list_reports()
        self.assertEqual(len(all_reports), 2)
        self.assertEqual(all_reports[0].report_code, saved_2.report_code)

        # Update status
        self.assertTrue(self.store.update_status(saved_1.id, "In Review"))
        self.assertTrue(self.store.update_status(saved_2.id, "Resolved"))

        fetched = self.store.get_report(saved_1.id)
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched.status, "In Review")
        self.assertEqual(fetched.location.source, "user_selected")

        # Filter tests
        in_review = self.store.list_reports(status_filter="In Review")
        self.assertEqual(len(in_review), 1)
        self.assertEqual(in_review[0].id, saved_1.id)

        potholes = self.store.list_reports(category_filter="pothole")
        self.assertEqual(len(potholes), 1)

        # Summary stats
        stats = self.store.get_summary_stats()
        self.assertEqual(stats["total"], 2)
        self.assertEqual(stats["in_review"], 1)
        self.assertEqual(stats["resolved"], 1)
        self.assertEqual(stats["high_severity"], 1)

        # Delete
        self.assertTrue(self.store.delete_report(saved_2.id))
        self.assertIsNone(self.store.get_report(saved_2.id))
        self.assertEqual(self.store.get_summary_stats()["total"], 1)

    def test_invalid_status_raises_value_error(self):
        analysis = _sample_analysis()
        loc = _sample_location()
        comp = generate_structured_complaint(analysis, loc)
        with self.assertRaises(ValueError):
            self.store.create_report(analysis, loc, comp, status="Unknown")

    def test_idempotent_submission_id_prevents_double_submit(self):
        analysis = _sample_analysis()
        loc = _sample_location()
        comp = generate_structured_complaint(analysis, loc, "Double click test")
        sub_id = generate_submission_id()

        first = self.store.create_report(
            analysis, loc, comp, user_description="Double click test", submission_id=sub_id
        )
        second = self.store.create_report(
            analysis, loc, comp, user_description="Double click test", submission_id=sub_id
        )

        self.assertEqual(first.id, second.id)
        self.assertEqual(first.report_code, second.report_code)
        self.assertEqual(self.store.get_summary_stats()["total"], 1)

    def test_duplicate_detection_exact_image_hash_and_similar_location(self):
        analysis = _sample_analysis("pothole", "High")
        loc = LocationDetails(latitude=19.076090, longitude=72.877426, address="MG Road")
        comp = generate_structured_complaint(analysis, loc, "Large pothole near bus stop!")
        img_hash = compute_image_hash(b"same-photo-bytes")

        saved = self.store.create_report(
            analysis,
            loc,
            comp,
            image_hash=img_hash,
            user_description="Large pothole near bus stop!",
            submission_id="sub-1",
        )

        # Exact same image submitted again
        dup_by_image = self.store.find_duplicate_reports(
            analysis,
            LocationDetails(latitude=19.076500, longitude=72.877800, address="MG Road"),
            user_description="Another wording",
            image_hash=img_hash,
        )
        self.assertEqual(len(dup_by_image), 1)
        self.assertEqual(dup_by_image[0].id, saved.id)

        # Slightly different GPS (~25m away) + normalized wording difference
        dup_by_loc_desc = self.store.find_duplicate_reports(
            analysis,
            LocationDetails(latitude=19.076250, longitude=72.877550, address="MG Road"),
            user_description="  large pothole near bus stop  ",
            image_hash=compute_image_hash(b"different-photo-bytes"),
        )
        self.assertEqual(len(dup_by_loc_desc), 1)
        self.assertEqual(dup_by_loc_desc[0].id, saved.id)

    def test_different_issue_or_location_not_flagged_as_duplicate(self):
        analysis = _sample_analysis("pothole", "High")
        loc = LocationDetails(latitude=19.076090, longitude=72.877426, address="MG Road")
        comp = generate_structured_complaint(analysis, loc, "Large pothole")
        self.store.create_report(
            analysis, loc, comp, user_description="Large pothole", submission_id="sub-base"
        )

        # Different category at same location
        diff_cat = self.store.find_duplicate_reports(
            _sample_analysis("broken streetlight", "Low"),
            loc,
            user_description="Large pothole",
        )
        self.assertEqual(len(diff_cat), 0)

        # Same category at a far location (> 100m away)
        far_loc = LocationDetails(latitude=19.120000, longitude=72.910000, address="Other Area")
        diff_loc = self.store.find_duplicate_reports(
            analysis,
            far_loc,
            user_description="Large pothole",
        )
        self.assertEqual(len(diff_loc), 0)

    def test_retry_after_failed_submission_succeeds_once(self):
        analysis = _sample_analysis()
        loc = _sample_location()
        comp = generate_structured_complaint(analysis, loc, "Retry test")
        sub_id = "retry-sub-001"

        # Invalid status fails cleanly before inserting any row
        with self.assertRaises(ValueError):
            self.store.create_report(
                analysis, loc, comp, submission_id=sub_id, status="InvalidStatus"
            )
        self.assertIsNone(self.store.get_by_submission_id(sub_id))

        # Retry with the same submission_id succeeds and creates exactly 1 row
        saved = self.store.create_report(
            analysis, loc, comp, submission_id=sub_id, status="Submitted"
        )
        self.assertIsNotNone(saved.id)
        self.assertEqual(self.store.get_summary_stats()["total"], 1)


class TestGeolocationAndGeocoding(unittest.TestCase):
    def test_parse_pending_none(self):
        coords, err = parse_geolocation_result(None)
        self.assertIsNone(coords)
        self.assertIsNone(err)

    def test_parse_valid_coordinates(self):
        coords, err = parse_geolocation_result(
            {"ok": True, "latitude": 19.0760912, "longitude": 72.8774264, "accuracy": 18.45}
        )
        self.assertIsNone(err)
        self.assertEqual(coords["latitude"], 19.076091)
        self.assertEqual(coords["longitude"], 72.877426)
        self.assertEqual(coords["accuracy"], 18.4)

    def test_parse_permission_denied_unavailable_and_timeout(self):
        _, denied = parse_geolocation_result({"ok": False, "code": 1})
        self.assertIn("permission was denied", denied.lower())

        _, unavailable = parse_geolocation_result({"ok": False, "code": 2})
        self.assertIn("unavailable", unavailable.lower())

        _, timeout = parse_geolocation_result({"ok": False, "code": 3})
        self.assertIn("timed out", timeout.lower())

        _, unsupported = parse_geolocation_result({"ok": False, "code": 0})
        self.assertIn("does not support", unsupported.lower())

    def test_reverse_geocode_success_and_graceful_failure(self):
        mock_ok = MagicMock()
        mock_ok.status_code = 200
        mock_ok.json.return_value = {"display_name": "MG Road, Mumbai, Maharashtra, India"}

        addr = reverse_geocode(19.07609, 72.877426, http_get=lambda *a, **k: mock_ok)
        self.assertEqual(addr, "MG Road, Mumbai, Maharashtra, India")

        def failing_get(*args, **kwargs):
            raise RuntimeError("network offline")

        self.assertIsNone(reverse_geocode(19.07609, 72.877426, http_get=failing_get))


if __name__ == "__main__":
    unittest.main()
