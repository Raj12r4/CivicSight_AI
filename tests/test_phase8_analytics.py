"""Unit tests for Phase 8 Dashboard Analytics and Filtering."""

import tempfile
import unittest
from pathlib import Path

from src.reports import (
    LocationDetails,
    ReportStore,
    build_category_distribution,
    build_recent_complaints_rows,
    build_severity_distribution,
    build_trend_series,
    compute_dashboard_metrics,
    filter_reports,
    generate_structured_complaint,
    get_mappable_reports,
)
from src.vision import CivicIssueAnalysis


def _make_report_in_store(
    store: ReportStore,
    category: str,
    severity: str,
    lat: float,
    lon: float,
    address: str,
    status: str = "Submitted",
    custom_label: str = None,
    sub_id: str = None,
):
    analysis = CivicIssueAnalysis(
        issue_category=category,
        custom_issue_label=custom_label,
        visible_observations=["Visible test issue"],
        estimated_severity=severity,
        safety_concerns=["Test concern"],
        limitations_and_uncertainty=["Test limit"],
    )
    loc = LocationDetails(latitude=lat, longitude=lon, address=address)
    comp = generate_structured_complaint(analysis, loc, f"Test {category}")
    return store.create_report(
        analysis, loc, comp, status=status, submission_id=sub_id
    )


class TestPhase8Analytics(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.store = ReportStore(Path(self._tmp.name) / "analytics.db")

    def tearDown(self):
        self._tmp.cleanup()

    def test_empty_database_analytics_graceful(self):
        reports = self.store.list_reports()
        metrics = compute_dashboard_metrics(reports)
        self.assertEqual(metrics["total"], 0)
        self.assertEqual(metrics["resolved"], 0)
        self.assertEqual(metrics["pending"], 0)
        self.assertEqual(metrics["high"], 0)
        self.assertEqual(metrics["medium"], 0)
        self.assertEqual(metrics["low"], 0)
        self.assertEqual(build_category_distribution(reports), [])
        self.assertEqual(
            build_severity_distribution(reports),
            [
                {"severity": "High", "count": 0},
                {"severity": "Medium", "count": 0},
                {"severity": "Low", "count": 0},
            ],
        )
        self.assertEqual(build_trend_series(reports, "Daily"), [])
        self.assertEqual(build_recent_complaints_rows(reports), [])

    def test_metrics_distributions_dedupe_and_new_complaint_update(self):
        r1 = _make_report_in_store(self.store, "pothole", "High", 19.07, 72.87, "MG Road", "Submitted")
        r2 = _make_report_in_store(self.store, "garbage accumulation", "Medium", 19.08, 72.88, "Market", "In Review")
        r3 = _make_report_in_store(self.store, "broken streetlight", "Low", 19.09, 72.89, "Park", "Resolved")

        reports = self.store.list_reports()
        # Pass a duplicated item to verify zero double-counting
        metrics = compute_dashboard_metrics(reports + [r1])
        self.assertEqual(metrics["total"], 3)
        self.assertEqual(metrics["resolved"], 1)
        self.assertEqual(metrics["pending"], 2)
        self.assertEqual(metrics["high"], 1)
        self.assertEqual(metrics["medium"], 1)
        self.assertEqual(metrics["low"], 1)

        cat_dist = dict((row["category"], row["count"]) for row in build_category_distribution(reports))
        self.assertEqual(cat_dist["Pothole"], 1)
        self.assertEqual(cat_dist["Garbage Accumulation"], 1)
        self.assertEqual(cat_dist["Broken Streetlight"], 1)

        # Adding a new complaint dynamically updates metrics
        _make_report_in_store(self.store, "pothole", "High", 19.10, 72.90, "Highway", "Submitted")
        updated = compute_dashboard_metrics(self.store.list_reports())
        self.assertEqual(updated["total"], 4)
        self.assertEqual(updated["high"], 2)
        self.assertEqual(updated["pending"], 3)

    def test_filters_by_category_severity_status_and_date(self):
        r1 = _make_report_in_store(self.store, "pothole", "High", 19.07, 72.87, "A", "Submitted")
        r2 = _make_report_in_store(self.store, "garbage accumulation", "Low", 19.08, 72.88, "B", "Resolved")

        # Update timestamps deterministically in SQLite for date range & trend testing
        with self.store._connect() as conn:
            conn.execute("UPDATE reports SET created_at = '2026-12-01 10:00:00 UTC' WHERE id = ?", (r1.id,))
            conn.execute("UPDATE reports SET created_at = '2026-12-20 14:30:00 UTC' WHERE id = ?", (r2.id,))
            conn.commit()

        reports = self.store.list_reports()
        self.assertEqual(len(filter_reports(reports, category_filter="pothole")), 1)
        self.assertEqual(len(filter_reports(reports, severity_filter="High")), 1)
        self.assertEqual(len(filter_reports(reports, status_filter="Resolved")), 1)

        from datetime import date
        ranged = filter_reports(reports, start_date=date(2026, 12, 10), end_date=date(2026, 12, 31))
        self.assertEqual(len(ranged), 1)
        self.assertEqual(ranged[0].id, r2.id)

        # Daily, weekly, monthly trends
        daily = build_trend_series(reports, "Daily")
        self.assertEqual(len(daily), 2)
        weekly = build_trend_series(reports, "Weekly")
        self.assertEqual(len(weekly), 2)
        monthly = build_trend_series(reports, "Monthly")
        self.assertEqual(monthly, [{"period": "2026-12", "count": 2}])

        # Recent complaints ordered newest first
        recent = build_recent_complaints_rows(reports)
        self.assertEqual(recent[0]["Submission Date"], "2026-12-20 14:30:00 UTC")
        self.assertEqual(recent[1]["Submission Date"], "2026-12-01 10:00:00 UTC")

    def test_mappable_reports_skips_missing_coordinates(self):
        r1 = _make_report_in_store(self.store, "pothole", "High", 19.07, 72.87, "Valid")
        r2 = _make_report_in_store(self.store, "water leakage", "Low", 19.08, 72.88, "Simulated Missing")
        # Simulate missing coordinate without modifying DB
        r2.location = None
        mappable = get_mappable_reports([r1, r2])
        self.assertEqual(len(mappable), 1)
        self.assertEqual(mappable[0].id, r1.id)


if __name__ == "__main__":
    unittest.main()
