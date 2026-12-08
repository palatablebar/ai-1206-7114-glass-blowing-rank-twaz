"""Unit tests for glory_hole_ranker module."""

from __future__ import annotations

import math
import unittest

from glass_blowing_rank.glory_hole_ranker.service import (
    GloryHoleRankerService,
    decimal_softmax_reference,
    shifted_logsumexp_softmax,
)


class TestGloryHoleRanker(unittest.TestCase):
    def setUp(self) -> None:
        self.ranker = GloryHoleRankerService(
            config_hash="cfg-v1-alpha",
            temperature_tau=0.5,
            ood_energy_threshold=20.0,
        )
        self.cands = [
            {
                "slot_id": "SLOT-A",
                "furnace_id": "F-1",
                "anneal_zone": "borosilicate_high",
                "temp_fit_score": 0.95,
                "technique_fit_score": 1.0,
                "kiln_match_score": 1.0,
                "raw_logit_prior": 2.0,
                "last_charge_min": 500,
                "window_start_min": 540,
                "window_end_min": 630,
                "color_pot_hue": "cobalt",
            },
            {
                "slot_id": "SLOT-B",
                "furnace_id": "F-2",
                "anneal_zone": "soda_lime_mid",
                "temp_fit_score": 0.70,
                "technique_fit_score": 0.8,
                "kiln_match_score": 0.45,
                "raw_logit_prior": 1.0,
                "last_charge_min": 510,
                "window_start_min": 540,
                "window_end_min": 630,
                "color_pot_hue": "emerald",
            },
            {
                "slot_id": "SLOT-C",
                "furnace_id": "F-3",
                "anneal_zone": "lead_crystal_low",
                "temp_fit_score": 0.55,
                "technique_fit_score": 0.2,
                "kiln_match_score": 0.45,
                "raw_logit_prior": -1.5,
                "last_charge_min": 480,
                "window_start_min": 540,
                "window_end_min": 630,
                "color_pot_hue": "crystal",
            },
        ]

    def test_extreme_500_logits_match_decimal_reference(self) -> None:
        logits = [500.0, 499.5, -500.0]
        lse, probs, log_probs = shifted_logsumexp_softmax(logits, temperature_tau=0.5)
        ref_lse, ref_probs = decimal_softmax_reference(logits, temperature_tau=0.5)
        self.assertTrue(math.isfinite(lse))
        self.assertAlmostEqual(lse, ref_lse, places=7)
        self.assertAlmostEqual(sum(probs), 1.0, places=10)
        for p, rp, lp in zip(probs, ref_probs, log_probs):
            self.assertFalse(math.isnan(p))
            self.assertLess(abs(p - rp), 1e-6)
            self.assertTrue(math.isfinite(lp))

    def test_extreme_all_negative_500_logits_avoid_underflow_zero_div(self) -> None:
        logits = [-500.0, -502.0, -504.0]
        lse, probs, _ = shifted_logsumexp_softmax(logits, temperature_tau=0.5)
        ref_lse, ref_probs = decimal_softmax_reference(logits, temperature_tau=0.5)
        self.assertTrue(math.isfinite(lse))
        self.assertAlmostEqual(lse, ref_lse, places=7)
        self.assertAlmostEqual(sum(probs), 1.0, places=10)
        for p, rp in zip(probs, ref_probs):
            self.assertLess(abs(p - rp), 1e-6)

    def test_config_hash_cache_hits_and_invalidation_on_change(self) -> None:
        first = self.ranker.rank(self.cands)
        self.assertFalse(first.cache_hit)
        self.assertEqual(first.config_hash, "cfg-v1-alpha")

        second = self.ranker.rank(self.cands)
        self.assertTrue(second.cache_hit)
        self.assertEqual(self.ranker.cache_stats()["cache_hits"], 1)

        evicted = self.ranker.invalidate_for_config("cfg-v2-beta", temperature_tau=1.5)
        self.assertEqual(evicted, 1)
        third = self.ranker.rank(self.cands)
        self.assertFalse(third.cache_hit)
        self.assertEqual(third.config_hash, "cfg-v2-beta")
        self.assertEqual(third.calibration.temperature_tau, 1.5)

    def test_ood_free_energy_triggers_rejection_flag(self) -> None:
        strict_ranker = GloryHoleRankerService(
            config_hash="cfg-strict",
            temperature_tau=1.0,
            ood_energy_threshold=5.0,
        )
        # All negative logits yield positive free energy > 5.0 -> OOD rejected.
        report = strict_ranker.rank(self.cands, direct_logits=[-10.0, -12.0, -14.0])
        self.assertTrue(report.calibration.ood_rejected)
        self.assertEqual(report.status, "OOD_REJECTED")
        self.assertEqual(report.calibration.ood_reason, "HIGH_FREE_ENERGY_OOD")

    def test_ranking_order_and_empty_candidate_handling(self) -> None:
        report = self.ranker.rank(self.cands)
        self.assertEqual(report.status, "OK")
        ids = [c.slot_id for c in report.ranked_candidates]
        self.assertEqual(ids, ["SLOT-A", "SLOT-B", "SLOT-C"])

        empty_report = self.ranker.rank([])
        self.assertEqual(empty_report.status, "EMPTY_CANDIDATES")
        self.assertTrue(empty_report.calibration.ood_rejected)

    def test_invalid_temperature_or_non_finite_logits_raise(self) -> None:
        with self.assertRaises(ValueError):
            shifted_logsumexp_softmax([1.0, 2.0], temperature_tau=0.0)
        with self.assertRaises(ValueError):
            shifted_logsumexp_softmax([1.0, float("nan")], temperature_tau=1.0)


if __name__ == "__main__":
    unittest.main()
