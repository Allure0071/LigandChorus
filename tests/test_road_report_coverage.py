"""Offline report inventory tests. No structure or model inputs."""

import unittest

from reproduction.dataset_v4_1.audit_road_reports import audit_report, read_panel


class ReportCoverageTest(unittest.TestCase):
    def test_historical_a_is_incomplete(self):
        panel = read_panel("A")
        rows = [{"key": p.upper(), "samples": [{}]} for p in panel]
        self.assertTrue(audit_report("A", panel, {"per_enzyme": rows})["coverage_ok"])
        old = audit_report("A", panel, {"per_enzyme": rows[:62]})
        self.assertFalse(old["coverage_ok"])
        self.assertEqual(old["missing"], 31)

    def test_same_count_does_not_prove_membership(self):
        panel = read_panel("B-1")
        rows = [
            {"key": f"{group}_{p}", "raw_key": p, "panel": group, "samples": [{}]}
            for p, group in panel.items()
        ]
        full = audit_report("B-1", panel, {"per_enzyme": rows})
        self.assertTrue(full["coverage_ok"])
        self.assertEqual(full["by_source"], {"cat": 40, "dev": 24})
        for change, field in [
            ({"raw_key": rows[1]["raw_key"]}, "duplicates"),
            ({"raw_key": "xxxx"}, "unexpected"),
            ({"samples": []}, "empty"),
            ({"panel": "unknown"}, "wrong_source"),
        ]:
            with self.subTest(field=field):
                altered = [rows[0] | change, *rows[1:]]
                result = audit_report("B-1", panel, {"per_enzyme": altered})
                self.assertFalse(result["coverage_ok"])
                self.assertEqual(result[field], 1)
