"""Unit tests for skimming_age_rerank module."""

from __future__ import annotations

import unittest

from glass_blowing_rank.skimming_age_rerank.service import (
    SkimmingAgeRerankService,
    half_open_overlaps,
)


class TestSkimmingAgeRerank(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = SkimmingAgeRerankService(
            config_hash="skim-v1",
            decay_lambda=0.01,
            decay_alpha=0.30,
            min_skim_buffer_min=10,
        )

    def test_adjacent_half_open_windows_do_not_overlap(self) -> None:
        self.assertFalse(half_open_overlaps(480, 540, 540, 630))
        self.assertFalse(half_open_overlaps(540, 630, 630, 690))
        self.assertTrue(half_open_overlaps(540, 630, 629, 690))
        self.assertTrue(half_open_overlaps(500, 541, 540, 630))

        cands = [
            {
                "slot_id": "S-ADJ",
                "furnace_id": "F-1",
                "anneal_zone": "borosilicate_high",
                "diversified_score": 5.0,
                "window_start_min": 540,
                "window_end_min": 630,
                "last_charge_min": 530,
            }
        ]
        windows = [
            {"window_id": "W-BEFORE", "furnace_id": "F-1", "start_min": 480, "end_min": 540},
            {"window_id": "W-AFTER", "furnace_id": "F-1", "start_min": 630, "end_min": 690},
        ]
        report = self.svc.rerank(cands, windows, reference_time_min=540)
        self.assertEqual(report.status, "OK")
        self.assertEqual(len(report.surviving_slots), 1)
        self.assertEqual(len(report.blocked_slots), 0)
        self.assertEqual(report.surviving_slots[0].minutes_to_next_skim, 0)

    def test_overlapping_skimming_window_blocks_slot_with_exact_minutes(self) -> None:
        cands = [
            {
                "slot_id": "S-BLOCKED",
                "furnace_id": "F-1",
                "anneal_zone": "borosilicate_high",
                "diversified_score": 8.0,
                "window_start_min": 540,
                "window_end_min": 630,
                "last_charge_min": 520,
            },
            {
                "slot_id": "S-OPEN",
                "furnace_id": "F-2",
                "anneal_zone": "soda_lime_mid",
                "diversified_score": 4.0,
                "window_start_min": 540,
                "window_end_min": 630,
                "last_charge_min": 520,
            },
        ]
        windows = [
            {"window_id": "W-SKIM", "furnace_id": "F-1", "start_min": 600, "end_min": 660},
        ]
        report = self.svc.rerank(cands, windows, reference_time_min=540)
        self.assertEqual(len(report.surviving_slots), 1)
        self.assertEqual(report.surviving_slots[0].slot_id, "S-OPEN")
        self.assertEqual(len(report.blocked_slots), 1)
        self.assertEqual(report.blocked_slots[0].slot_id, "S-BLOCKED")
        self.assertEqual(report.blocked_slots[0].overlap_minutes, 30)

    def test_residual_heat_age_decay_orders_fresher_slot_higher_on_tie(self) -> None:
        cands = [
            {
                "slot_id": "S-STALE",
                "furnace_id": "F-1",
                "anneal_zone": "borosilicate_high",
                "diversified_score": 5.0,
                "window_start_min": 600,
                "window_end_min": 660,
                "last_charge_min": 420,
            },
            {
                "slot_id": "S-FRESH",
                "furnace_id": "F-2",
                "anneal_zone": "borosilicate_high",
                "diversified_score": 5.0,
                "window_start_min": 600,
                "window_end_min": 660,
                "last_charge_min": 595,
            },
        ]
        report = self.svc.rerank(cands, [], reference_time_min=600)
        self.assertEqual([s.slot_id for s in report.surviving_slots], ["S-FRESH", "S-STALE"])
        self.assertGreater(
            report.surviving_slots[0].decay_factor,
            report.surviving_slots[1].decay_factor,
        )

    def test_mixed_length_batch_matches_single_request_invariance(self) -> None:
        base_pool = [
            {
                "slot_id": f"SLOT-{i}",
                "furnace_id": f"F-{i}",
                "anneal_zone": "borosilicate_high",
                "diversified_score": 6.0 - 0.3 * i,
                "window_start_min": 600,
                "window_end_min": 680,
                "last_charge_min": 540 + 5 * i,
            }
            for i in range(8)
        ]
        windows = [{"window_id": "W-F2", "furnace_id": "F-2", "start_min": 650, "end_min": 700}]
        batch_reqs = [
            (base_pool[:1], 600),
            (base_pool[:3], 605),
            (base_pool[:8], 610),
            (base_pool[:2], 615),
            (base_pool[:5], 620),
            (base_pool[:1], 625),
            (base_pool[:7], 630),
            (base_pool[:4], 635),
        ]
        batch_results = self.svc.rerank_batch(batch_reqs, windows)
        self.assertEqual(len(batch_results), 8)
        self.assertEqual(batch_results[0].padded_width, 8)
        self.assertEqual(batch_results[0].original_length, 1)

        for idx, (cands, ref_t) in enumerate(batch_reqs):
            single = self.svc.rerank(cands, windows, reference_time_min=ref_t)
            batched = batch_results[idx].report
            self.assertEqual(
                [s.slot_id for s in batched.surviving_slots],
                [s.slot_id for s in single.surviving_slots],
            )
            for bs, ss in zip(batched.surviving_slots, single.surviving_slots):
                self.assertLess(abs(bs.final_score - ss.final_score), 1e-6)
                self.assertLess(abs(bs.decay_factor - ss.decay_factor), 1e-12)

    def test_degenerate_zero_and_inverted_windows_are_quarantined(self) -> None:
        cands = [
            {
                "slot_id": "S-1",
                "furnace_id": "F-1",
                "anneal_zone": "soda_lime_mid",
                "diversified_score": 3.0,
                "window_start_min": 600,
                "window_end_min": 660,
                "last_charge_min": 580,
            }
        ]
        windows = [
            {"window_id": "W-ZERO", "furnace_id": "F-1", "start_min": 620, "end_min": 620},
            {"window_id": "W-INV", "furnace_id": "F-1", "start_min": 650, "end_min": 610},
        ]
        report = self.svc.rerank(cands, windows, reference_time_min=600)
        self.assertEqual(len(report.surviving_slots), 1)
        self.assertEqual(len(report.invalid_windows), 2)
        reasons = {w.window_id: w.reason_code for w in report.invalid_windows}
        self.assertEqual(reasons["W-ZERO"], "ZERO_LENGTH_WINDOW")
        self.assertEqual(reasons["W-INV"], "INVERTED_WINDOW")

    def test_config_invalidation_clears_skimming_cache(self) -> None:
        cands = [
            {
                "slot_id": "S-1",
                "furnace_id": "F-1",
                "anneal_zone": "soda_lime_mid",
                "diversified_score": 4.0,
                "window_start_min": 600,
                "window_end_min": 660,
                "last_charge_min": 560,
            }
        ]
        first = self.svc.rerank(cands, [], reference_time_min=600)
        self.assertFalse(first.cache_hit)
        second = self.svc.rerank(cands, [], reference_time_min=600)
        self.assertTrue(second.cache_hit)

        evicted = self.svc.invalidate_for_config("skim-v2", decay_lambda=0.02, decay_alpha=0.2)
        self.assertEqual(evicted, 1)
        third = self.svc.rerank(cands, [], reference_time_min=600)
        self.assertFalse(third.cache_hit)
        self.assertEqual(third.config_hash, "skim-v2")
        self.assertLess(third.surviving_slots[0].final_score, first.surviving_slots[0].final_score)


if __name__ == "__main__":
    unittest.main()
