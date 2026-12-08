"""Unit tests for color_zone_div_mix module."""

from __future__ import annotations

import unittest

from glass_blowing_rank.color_zone_div_mix.service import (
    ColorZoneDivMixService,
    allocate_quotas_largest_remainder,
)


class TestColorZoneDivMix(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = ColorZoneDivMixService(
            window_size=3,
            max_per_window=1,
            max_consecutive=1,
            diversity_penalty=0.15,
            zone_weights={
                "borosilicate_high": 0.45,
                "soda_lime_mid": 0.35,
                "lead_crystal_low": 0.20,
            },
        )

    def test_largest_remainder_conserves_total_seats_across_awkward_fractions(self) -> None:
        weights = {
            "borosilicate_high": 0.333,
            "soda_lime_mid": 0.333,
            "lead_crystal_low": 0.334,
        }
        for total in (1, 2, 5, 7, 10, 13, 19):
            alloc = allocate_quotas_largest_remainder(total, weights)
            self.assertTrue(alloc.conserved)
            self.assertEqual(sum(alloc.quotas.values()), total)

        # Classic 0.45 / 0.35 / 0.20 over 7 seats -> exact [3.15, 2.45, 1.40] -> floors [3,2,1]=6, rem [0.15,0.45,0.40] -> +1 to soda -> [3,3,1]=7
        alloc_7 = allocate_quotas_largest_remainder(
            7, {"borosilicate_high": 0.45, "soda_lime_mid": 0.35, "lead_crystal_low": 0.20}
        )
        self.assertEqual(alloc_7.quotas, {"borosilicate_high": 3, "soda_lime_mid": 3, "lead_crystal_low": 1})
        self.assertEqual(sum(alloc_7.quotas.values()), 7)

    def test_sliding_window_prevents_consecutive_zone_domination(self) -> None:
        # Top 4 highest-scoring slots are all borosilicate_high; diversifier must interleave zones.
        cands = [
            {"slot_id": "B-1", "furnace_id": "F1", "anneal_zone": "borosilicate_high", "utility_logit": 9.9},
            {"slot_id": "B-2", "furnace_id": "F2", "anneal_zone": "borosilicate_high", "utility_logit": 9.8},
            {"slot_id": "B-3", "furnace_id": "F3", "anneal_zone": "borosilicate_high", "utility_logit": 9.7},
            {"slot_id": "B-4", "furnace_id": "F4", "anneal_zone": "borosilicate_high", "utility_logit": 9.6},
            {"slot_id": "S-1", "furnace_id": "F5", "anneal_zone": "soda_lime_mid", "utility_logit": 8.0},
            {"slot_id": "S-2", "furnace_id": "F6", "anneal_zone": "soda_lime_mid", "utility_logit": 7.9},
            {"slot_id": "L-1", "furnace_id": "F7", "anneal_zone": "lead_crystal_low", "utility_logit": 7.0},
            {"slot_id": "L-2", "furnace_id": "F8", "anneal_zone": "lead_crystal_low", "utility_logit": 6.9},
        ]
        # With balanced 2/2/2 quotas over 6 seats, window_size=3 max_per_window=1 achieves 0 violations.
        schedule = self.svc.diversify(
            cands,
            total_seats=6,
            zone_weights={"borosilicate_high": 0.34, "soda_lime_mid": 0.33, "lead_crystal_low": 0.33},
        )
        self.assertEqual(schedule.total_seats_filled, 6)
        self.assertEqual(schedule.max_consecutive_observed, 1)
        self.assertEqual(schedule.window_violations, 0)
        zones = [item.anneal_zone for item in schedule.items]
        for i in range(len(zones) - 1):
            self.assertNotEqual(zones[i], zones[i + 1])

        # With 3/2/1 quotas over 6 seats, max_consecutive=1 still prevents any adjacent same-zone streak.
        asymmetric = self.svc.diversify(cands, total_seats=6)
        self.assertEqual(asymmetric.max_consecutive_observed, 1)
        self.assertEqual(asymmetric.actual_zone_counts["borosilicate_high"], 3)

    def test_supply_scarcity_redistributes_quotas_and_preserves_sum(self) -> None:
        # Only 1 lead_crystal_low slot available; surplus must be redistributed to other zones.
        cands = [
            {"slot_id": "B-1", "furnace_id": "F1", "anneal_zone": "borosilicate_high", "utility_logit": 5.0},
            {"slot_id": "B-2", "furnace_id": "F2", "anneal_zone": "borosilicate_high", "utility_logit": 4.8},
            {"slot_id": "B-3", "furnace_id": "F3", "anneal_zone": "borosilicate_high", "utility_logit": 4.6},
            {"slot_id": "S-1", "furnace_id": "F4", "anneal_zone": "soda_lime_mid", "utility_logit": 4.5},
            {"slot_id": "S-2", "furnace_id": "F5", "anneal_zone": "soda_lime_mid", "utility_logit": 4.4},
            {"slot_id": "S-3", "furnace_id": "F6", "anneal_zone": "soda_lime_mid", "utility_logit": 4.3},
            {"slot_id": "L-1", "furnace_id": "F7", "anneal_zone": "lead_crystal_low", "utility_logit": 4.0},
        ]
        schedule = self.svc.diversify(
            cands,
            total_seats=6,
            zone_weights={"borosilicate_high": 0.2, "soda_lime_mid": 0.2, "lead_crystal_low": 0.6},
        )
        self.assertEqual(schedule.total_seats_filled, 6)
        self.assertEqual(sum(schedule.actual_zone_counts.values()), 6)
        self.assertEqual(schedule.actual_zone_counts["lead_crystal_low"], 1)
        self.assertTrue(schedule.quota_allocation.conserved)

    def test_empty_input_and_zero_seats_return_cleanly(self) -> None:
        empty_sched = self.svc.diversify([], total_seats=5)
        self.assertEqual(empty_sched.status, "EMPTY_INPUT")
        self.assertEqual(empty_sched.total_seats_filled, 0)

        zero_sched = self.svc.diversify(
            [{"slot_id": "B-1", "anneal_zone": "borosilicate_high", "utility_logit": 1.0}],
            total_seats=0,
        )
        self.assertEqual(zero_sched.status, "ZERO_SEATS")
        self.assertEqual(zero_sched.total_seats_filled, 0)

    def test_fallback_relaxes_window_when_only_one_zone_exists(self) -> None:
        cands = [
            {"slot_id": f"B-{i}", "furnace_id": f"F-{i}", "anneal_zone": "borosilicate_high", "utility_logit": 5.0 - i}
            for i in range(4)
        ]
        schedule = self.svc.diversify(cands, total_seats=3)
        self.assertEqual(schedule.total_seats_filled, 3)
        self.assertGreater(schedule.window_violations, 0)
        self.assertTrue(any(item.relaxed_window for item in schedule.items))

    def test_invalid_quota_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            allocate_quotas_largest_remainder(-1, {"borosilicate_high": 1.0})
        with self.assertRaises(ValueError):
            allocate_quotas_largest_remainder(3, {"borosilicate_high": 0.0, "soda_lime_mid": 0.0})


if __name__ == "__main__":
    unittest.main()
