"""Unit tests for anneal_welford_norm module."""

from __future__ import annotations

import math
import unittest

from glass_blowing_rank.anneal_welford_norm.service import (
    AnnealWelfordNormService,
    WelfordAccumulator,
    compute_decimal_reference_stats,
)


class TestAnnealWelfordNorm(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = AnnealWelfordNormService(eps=1e-8, z_clip=6.0)

    def test_large_constant_offset_matches_decimal_without_negative_variance(self) -> None:
        # Under 1e5 offset + tiny perturbation, naive E[x^2] - E[x]^2 cancels catastrophically.
        values = [100000.0012, 100000.0028, 100000.0019, 100000.0021]
        acc = WelfordAccumulator("thermal_stability", eps=1e-8)
        acc.update_many(values)
        stats = acc.finalize()

        ref_mean, ref_var, ref_std = compute_decimal_reference_stats(values, eps=1e-8)
        self.assertGreaterEqual(stats.variance, 0.0)
        self.assertFalse(math.isnan(stats.std_dev))
        self.assertAlmostEqual(stats.mean, ref_mean, places=9)
        self.assertAlmostEqual(stats.variance, ref_var, places=12)
        self.assertAlmostEqual(stats.std_dev, ref_std, places=9)

    def test_constant_feature_row_avoids_zero_division_and_outputs_zeros(self) -> None:
        candidates = [
            {
                "slot_id": f"S-{i}",
                "thermal_stability": 100000.0 + i * 0.001,
                "residual_heat_kj": 500000.0,
                "crucible_temp_c": 1120.0,
                "glory_hole_temp_c": 1150.0,
            }
            for i in range(4)
        ]
        report = self.svc.normalize_batch(candidates)
        self.assertEqual(report.status, "OK")
        self.assertTrue(report.feature_stats["residual_heat_kj"].is_constant)
        self.assertTrue(report.feature_stats["crucible_temp_c"].is_constant)
        self.assertGreater(report.feature_stats["residual_heat_kj"].std_dev, 0.0)
        for row in report.normalized_rows:
            self.assertEqual(row.z_scores["residual_heat_kj"], 0.0)
            self.assertEqual(row.z_scores["crucible_temp_c"], 0.0)
            self.assertTrue(math.isfinite(row.rms_norm))

    def test_chan_parallel_merge_matches_single_pass_accumulator(self) -> None:
        left_vals = [1120.5, 1135.2, 1108.4, 1142.0]
        right_vals = [1095.8, 1160.1, 1128.3]
        full = WelfordAccumulator("crucible_temp_c")
        full.update_many(left_vals + right_vals)

        a = WelfordAccumulator("crucible_temp_c")
        a.update_many(left_vals)
        b = WelfordAccumulator("crucible_temp_c")
        b.update_many(right_vals)
        merged = a.merge(b)

        s_full = full.finalize()
        s_merged = merged.finalize()
        self.assertEqual(s_merged.count, s_full.count)
        self.assertAlmostEqual(s_merged.mean, s_full.mean, places=10)
        self.assertAlmostEqual(s_merged.variance, s_full.variance, places=10)
        self.assertAlmostEqual(s_merged.std_dev, s_full.std_dev, places=10)

    def test_empty_telemetry_and_single_row_behave_safely(self) -> None:
        empty_report = self.svc.normalize_batch([])
        self.assertEqual(empty_report.status, "EMPTY_TELEMETRY")
        self.assertEqual(len(empty_report.normalized_rows), 0)

        single_report = self.svc.normalize_batch(
            [
                {
                    "slot_id": "SOLO-1",
                    "thermal_stability": 0.92,
                    "residual_heat_kj": 410.0,
                    "crucible_temp_c": 1140.0,
                    "glory_hole_temp_c": 1165.0,
                }
            ]
        )
        self.assertEqual(single_report.status, "OK")
        for val in single_report.normalized_rows[0].z_scores.values():
            self.assertEqual(val, 0.0)

    def test_z_clipping_bounds_outlier_z_scores(self) -> None:
        svc = AnnealWelfordNormService(eps=1e-8, z_clip=2.5)
        cands = [
            {
                "slot_id": f"N-{i}",
                "thermal_stability": 0.90,
                "residual_heat_kj": 400.0,
                "crucible_temp_c": 1100.0,
                "glory_hole_temp_c": 1120.0,
            }
            for i in range(15)
        ]
        cands.append(
            {
                "slot_id": "OUTLIER",
                "thermal_stability": 10.0,
                "residual_heat_kj": 9000.0,
                "crucible_temp_c": 1700.0,
                "glory_hole_temp_c": 1750.0,
            }
        )
        report = svc.normalize_batch(cands)
        out_row = [r for r in report.normalized_rows if r.slot_id == "OUTLIER"][0]
        self.assertEqual(out_row.z_scores["thermal_stability"], 2.5)
        self.assertTrue(out_row.clipped_flags["thermal_stability"])

    def test_rejects_non_finite_values_in_series_or_batch(self) -> None:
        with self.assertRaises(ValueError):
            self.svc.normalize_series([1100.0, float("nan"), 1120.0])
        with self.assertRaises(ValueError):
            self.svc.normalize_batch(
                [
                    {
                        "slot_id": "BAD",
                        "thermal_stability": float("inf"),
                        "residual_heat_kj": 300.0,
                        "crucible_temp_c": 1100.0,
                        "glory_hole_temp_c": 1120.0,
                    }
                ]
            )


if __name__ == "__main__":
    unittest.main()
