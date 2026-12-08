"""Unit tests for furnace_ndcg_eval module."""

from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

from glass_blowing_rank.furnace_ndcg_eval.service import (
    FurnaceNdcgEvalService,
    compute_dcg_at_k,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TestFurnaceNdcgEval(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = FurnaceNdcgEvalService()

    def test_perfect_ranking_yields_ndcg_and_mrr_one(self) -> None:
        case = {
            "query_id": "Q-PERF",
            "predictions": [
                {"slot_id": "A", "anneal_zone": "borosilicate_high"},
                {"slot_id": "B", "anneal_zone": "soda_lime_mid"},
                {"slot_id": "C", "anneal_zone": "lead_crystal_low"},
            ],
            "ground_truth": {"A": 3, "B": 2, "C": 1},
        }
        out = self.svc.evaluate_query(case, k=3)
        self.assertEqual(out.bucket, "EVALUATED")
        self.assertAlmostEqual(out.ndcg_at_k or 0.0, 1.0, places=7)
        self.assertAlmostEqual(out.reciprocal_rank or 0.0, 1.0, places=7)
        self.assertAlmostEqual(out.zone_coverage, 1.0, places=6)

    def test_empty_and_all_negative_buckets_avoid_zero_division(self) -> None:
        empty_rel = {
            "query_id": "Q-EMPTY",
            "predictions": [{"slot_id": "A", "anneal_zone": "borosilicate_high"}],
            "ground_truth": {},
        }
        all_neg = {
            "query_id": "Q-NEG",
            "predictions": [{"slot_id": "A", "anneal_zone": "borosilicate_high"}],
            "ground_truth": {"A": 0, "B": 0, "C": -1},
        }
        out_empty = self.svc.evaluate_query(empty_rel, k=5)
        out_neg = self.svc.evaluate_query(all_neg, k=5)
        self.assertEqual(out_empty.bucket, "EMPTY_RELEVANT_SET")
        self.assertIsNone(out_empty.ndcg_at_k)
        self.assertEqual(out_neg.bucket, "ALL_NEGATIVE_BUCKET")
        self.assertIsNone(out_neg.ndcg_at_k)

        report = self.svc.evaluate_dataset([empty_rel, all_neg], k=5)
        self.assertEqual(report.status, "NO_SCORABLE_QUERIES")
        self.assertEqual(report.scored_queries, 0)
        self.assertEqual(report.mean_ndcg_at_k, 0.0)
        self.assertEqual(report.bucket_counts["EMPTY_RELEVANT_SET"], 1)
        self.assertEqual(report.bucket_counts["ALL_NEGATIVE_BUCKET"], 1)

    def test_empty_predictions_counts_as_zero_in_scored_denominator(self) -> None:
        c1 = {
            "query_id": "Q-HIT",
            "predictions": [{"slot_id": "A", "anneal_zone": "borosilicate_high"}],
            "ground_truth": {"A": 2},
        }
        c2 = {
            "query_id": "Q-MISS",
            "predictions": [],
            "ground_truth": {"A": 3},
        }
        report = self.svc.evaluate_dataset([c1, c2], k=5)
        self.assertEqual(report.scored_queries, 2)
        self.assertEqual(report.bucket_counts["EMPTY_PREDICTIONS"], 1)
        self.assertAlmostEqual(report.mean_ndcg_at_k, 0.5, places=6)
        self.assertAlmostEqual(report.mean_mrr, 0.5, places=6)

    def test_sample_eval_dataset_partitions_all_four_buckets(self) -> None:
        path = PROJECT_ROOT / "sample_data" / "furnace_eval_cases.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        report = self.svc.evaluate_dataset(
            payload["cases"],
            k=payload["k"],
            required_zones=payload["required_zones"],
        )
        self.assertEqual(report.status, "OK")
        self.assertEqual(report.total_queries, 5)
        self.assertEqual(report.scored_queries, 3)
        self.assertEqual(report.bucket_counts["EVALUATED"], 2)
        self.assertEqual(report.bucket_counts["EMPTY_RELEVANT_SET"], 1)
        self.assertEqual(report.bucket_counts["ALL_NEGATIVE_BUCKET"], 1)
        self.assertEqual(report.bucket_counts["EMPTY_PREDICTIONS"], 1)
        self.assertTrue(math.isfinite(report.mean_ndcg_at_k))

    def test_dcg_cutoff_and_empty_dataset_handling(self) -> None:
        self.assertEqual(compute_dcg_at_k([], 5), 0.0)
        self.assertGreater(compute_dcg_at_k([3, 2, 1], 3), compute_dcg_at_k([3, 2, 1], 2))
        empty_ds = self.svc.evaluate_dataset([], k=5)
        self.assertEqual(empty_ds.status, "EMPTY_DATASET")
        self.assertEqual(empty_ds.mean_ndcg_at_k, 0.0)

    def test_invalid_k_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            self.svc.evaluate_query({"query_id": "Q1", "predictions": [], "ground_truth": {}}, k=0)
        with self.assertRaises(ValueError):
            self.svc.evaluate_dataset([], k=0)


if __name__ == "__main__":
    unittest.main()
