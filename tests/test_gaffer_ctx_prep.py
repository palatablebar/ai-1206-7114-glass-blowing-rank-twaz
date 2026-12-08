"""Unit tests for gaffer_ctx_prep module."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from glass_blowing_rank.gaffer_ctx_prep.service import (
    GafferContextPrepService,
    RequestValidationError,
    normalize_technique,
    normalize_zone,
    parse_clean_float,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TestGafferContextPrep(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = GafferContextPrepService()
        self.base_req = {
            "request_id": "REQ-TEST-01",
            "gaffer_name": "Elena Rostova",
            "crucible_temp_min_c": 1080,
            "crucible_temp_max_c": 1180,
            "required_kiln_type": "borosilicate_high",
            "technique": "cased_overlay",
            "duration_minutes": 60,
            "slot_start_min": 540,
            "slot_end_min": 600,
        }

    def test_parses_chinese_aliases_and_unit_strings(self) -> None:
        raw_req = {
            "request_id": "REQ-CN-01",
            "gaffer_name": "张匠师",
            "crucible_temp_min_c": "1,190℃",
            "crucible_temp_max_c": "1,070 °C",
            "required_kiln_type": "硼硅高温",
            "technique": "套料",
            "duration_minutes": "90",
            "slot_start_min": 600,
            "slot_end_min": 690,
        }
        parsed = self.svc.parse_request(raw_req)
        self.assertTrue(parsed.swapped_temp_bounds)
        self.assertEqual(parsed.crucible_temp_min_c, 1070.0)
        self.assertEqual(parsed.crucible_temp_max_c, 1190.0)
        self.assertEqual(parsed.required_kiln_type, "borosilicate_high")
        self.assertEqual(parsed.technique, "cased_overlay")
        self.assertEqual(parsed.duration_minutes, 90)

    def test_rejects_invalid_request_bounds(self) -> None:
        bad_dur = dict(self.base_req, duration_minutes=0)
        with self.assertRaises(RequestValidationError):
            self.svc.parse_request(bad_dur)

        bad_win = dict(self.base_req, slot_start_min=700, slot_end_min=650)
        with self.assertRaises(RequestValidationError):
            self.svc.parse_request(bad_win)

        bad_phys = dict(self.base_req, crucible_temp_min_c=150)
        with self.assertRaises(RequestValidationError):
            self.svc.parse_request(bad_phys)

    def test_quarantines_dirty_candidates_with_explicit_reason_codes(self) -> None:
        dirty_path = PROJECT_ROOT / "sample_data" / "gaffer_candidates_dirty.json"
        payload = json.loads(dirty_path.read_text(encoding="utf-8"))
        report = self.svc.prepare(payload["request"], payload["candidates"])
        self.assertEqual(len(report.prepared_slots), 4)
        self.assertEqual(len(report.quarantined), 3)
        codes = {q.slot_id: q.reason_code for q in report.quarantined}
        self.assertEqual(codes["DIRTY-BAD-NAN"], "NON_FINITE_METRIC")
        self.assertEqual(codes["DIRTY-BAD-WIN"], "NEGATIVE_WINDOW")
        self.assertEqual(codes["DIRTY-BAD-ZONE"], "UNKNOWN_ZONE")

    def test_temp_fit_prefers_midpoint_inside_crucible_range(self) -> None:
        candidates = [
            {
                "slot_id": "S-MID",
                "furnace_id": "F-1",
                "glory_hole_temp_c": 1150,
                "crucible_temp_c": 1130,
                "anneal_zone": "borosilicate_high",
                "supported_techniques": ["cased_overlay"],
                "bench_capacity": 2,
                "thermal_stability": 0.9,
                "residual_heat_kj": 400,
                "window_start_min": 540,
                "window_end_min": 600,
            },
            {
                "slot_id": "S-OUT",
                "furnace_id": "F-2",
                "glory_hole_temp_c": 1000,
                "crucible_temp_c": 960,
                "anneal_zone": "borosilicate_high",
                "supported_techniques": ["cased_overlay"],
                "bench_capacity": 2,
                "thermal_stability": 0.9,
                "residual_heat_kj": 400,
                "window_start_min": 540,
                "window_end_min": 600,
            },
        ]
        report = self.svc.prepare(self.base_req, candidates)
        by_id = {s.slot_id: s for s in report.prepared_slots}
        self.assertGreater(by_id["S-MID"].temp_fit_score, by_id["S-OUT"].temp_fit_score)

    def test_alias_helpers_and_sentinel_rejection(self) -> None:
        self.assertEqual(normalize_zone("钠钙中温"), "soda_lime_mid")
        self.assertEqual(normalize_zone("铅晶低温"), "lead_crystal_low")
        self.assertEqual(normalize_technique("自由吹制"), "free_blown")
        self.assertEqual(normalize_technique("拉丝"), "cane_pulling")
        self.assertEqual(parse_clean_float("1,245.5 ℃", "temp"), 1245.5)
        with self.assertRaises(ValueError):
            parse_clean_float("N/A", "temp")
        with self.assertRaises(ValueError):
            parse_clean_float(float("nan"), "temp")

    def test_quarantines_missing_identifier_and_empty_techniques(self) -> None:
        cands = [
            {
                "slot_id": "",
                "furnace_id": "F-1",
                "glory_hole_temp_c": 1120,
                "crucible_temp_c": 1100,
                "anneal_zone": "soda_lime_mid",
                "supported_techniques": ["free_blown"],
                "thermal_stability": 0.9,
                "residual_heat_kj": 350,
                "window_start_min": 540,
                "window_end_min": 600,
            },
            {
                "slot_id": "S-NO-TECH",
                "furnace_id": "F-2",
                "glory_hole_temp_c": 1120,
                "crucible_temp_c": 1100,
                "anneal_zone": "soda_lime_mid",
                "supported_techniques": [],
                "thermal_stability": 0.9,
                "residual_heat_kj": 350,
                "window_start_min": 540,
                "window_end_min": 600,
            },
        ]
        report = self.svc.prepare(self.base_req, cands)
        self.assertEqual(len(report.prepared_slots), 0)
        self.assertEqual(report.quarantined[0].reason_code, "MISSING_IDENTIFIER")
        self.assertEqual(report.quarantined[1].reason_code, "UNSUPPORTED_TECHNIQUE")


if __name__ == "__main__":
    unittest.main()
