"""Offline checks for the V4 evaluation labels. No structure or training inputs."""

import json
from pathlib import Path
from unittest import TestCase

from reproduction.enzyme_v4.scripts.stage5_build_t1_test_and_dates import annotate_panel_ec
from reproduction.enzyme_v4.scripts.stage5_final_audit_v4 import count_panel_ec


class TestPanelEC(TestCase):
    def test_reviewed_correction_and_legacy_classes(self):
        dev = [{"key": "legacy", "ec1": "6"}]
        rare = [
            {"key": pdb, "pdb_id": pdb, "primary_ec1": cls}
            for pdb, cls in [("4qbb", "2"), ("multi", "7"), ("missing", "1")]
        ]
        numbers = {"4qbb": ["3.4.22.46"], "multi": ["2.1.1.86", "7.2.1.4"], "missing": []}
        annotate_panel_ec(dev, rare, numbers)
        self.assertEqual(count_panel_ec(dev + rare), {"1": 1, "3": 1, "6": 1, "7": 1})
        self.assertEqual(rare[0]["ec1"], ["3"])
        self.assertEqual(rare[2]["ec_numbers"], [])
        self.assertEqual(dev[0]["ec1"], "6")

    def test_conflicting_or_incomplete_fields(self):
        row = {"key": "sample", "pdb_id": "sample", "primary_ec1": "2", "ec1": ["2"]}
        with self.assertRaises(ValueError):
            annotate_panel_ec([], [row], {"sample": ["3.1.1.1"]})
        for change in ({"ec1": ["1"]}, {"ec_numbers": ["2"]}, {"ec_numbers": ["3.1.1.1"]}):
            with self.assertRaises(ValueError):
                count_panel_ec([row | change])

    def test_released_rare12(self):
        results = Path(__file__).resolve().parents[1] / "reproduction/enzyme_v4/results"
        lines = (results / "test_v4_rare12_panel.jsonl").read_text(encoding="utf-8").splitlines()
        panel = [json.loads(line) for line in lines]
        self.assertEqual(len({r["key"] for r in panel}), 12)
        self.assertEqual(count_panel_ec(panel), {"1": 2, "2": 2, "3": 4, "4": 1, "7": 3})
