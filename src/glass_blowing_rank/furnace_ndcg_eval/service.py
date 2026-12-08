"""Offline NDCG@k, MRR, and annealing-zone diversity coverage evaluator."""

from __future__ import annotations

import math
from typing import Any, Sequence

from .contracts import (
    BUCKETS,
    EvalAggregateReport,
    QueryEvalOutcome,
)


def compute_dcg_at_k(relevances: Sequence[float], k: int) -> float:
    """Compute Discounted Cumulative Gain at cutoff k using exponential gains."""
    if k <= 0 or not relevances:
        return 0.0
    total = 0.0
    for idx, rel in enumerate(relevances[:k], start=1):
        gain = (2.0 ** max(0.0, float(rel))) - 1.0
        total += gain / math.log2(idx + 1)
    return total


class FurnaceNdcgEvalService:
    """Computes NDCG@k, MRR, and color-zone coverage with safe empty/negative bucketing."""

    DEFAULT_ZONES: tuple[str, ...] = (
        "borosilicate_high",
        "soda_lime_mid",
        "lead_crystal_low",
    )

    def evaluate_query(
        self,
        case: dict[str, Any],
        k: int = 5,
        required_zones: Sequence[str] | None = None,
    ) -> QueryEvalOutcome:
        """Evaluate a single query case and classify degenerate ground-truth buckets."""
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        query_id = str(case.get("query_id") or "UNKNOWN-QUERY")
        predictions = case.get("predictions") or []
        ground_truth = case.get("ground_truth") or {}
        req_zones = tuple(required_zones) if required_zones else self.DEFAULT_ZONES

        top_preds = list(predictions[:k])
        observed_zones: list[str] = []
        for pred in top_preds:
            if isinstance(pred, dict):
                zone = str(pred.get("anneal_zone", "")).strip()
            else:
                zone = ""
            if zone and zone not in observed_zones:
                observed_zones.append(zone)

        if req_zones:
            hit_zones = sum(1 for z in req_zones if z in observed_zones)
            coverage = hit_zones / float(len(req_zones))
        else:
            coverage = 0.0

        if not isinstance(ground_truth, dict) or len(ground_truth) == 0:
            return QueryEvalOutcome(
                query_id=query_id,
                bucket="EMPTY_RELEVANT_SET",
                ndcg_at_k=None,
                reciprocal_rank=None,
                zone_coverage=round(coverage, 6),
                observed_zones=tuple(observed_zones),
            )

        rel_values = [float(v) for v in ground_truth.values()]
        ideal_sorted = sorted((r for r in rel_values if r > 0.0), reverse=True)
        idcg = compute_dcg_at_k(ideal_sorted, k)
        if idcg <= 0.0:
            return QueryEvalOutcome(
                query_id=query_id,
                bucket="ALL_NEGATIVE_BUCKET",
                ndcg_at_k=None,
                reciprocal_rank=None,
                zone_coverage=round(coverage, 6),
                observed_zones=tuple(observed_zones),
            )

        if not top_preds:
            return QueryEvalOutcome(
                query_id=query_id,
                bucket="EMPTY_PREDICTIONS",
                ndcg_at_k=0.0,
                reciprocal_rank=0.0,
                zone_coverage=0.0,
                observed_zones=(),
            )

        pred_rels: list[float] = []
        rr = 0.0
        for rank_idx, pred in enumerate(top_preds, start=1):
            slot_id = str(pred["slot_id"]) if isinstance(pred, dict) else str(pred)
            rel = float(ground_truth.get(slot_id, 0.0))
            pred_rels.append(rel)
            if rr == 0.0 and rel > 0.0:
                rr = 1.0 / float(rank_idx)

        dcg = compute_dcg_at_k(pred_rels, k)
        ndcg = min(1.0, dcg / idcg)
        return QueryEvalOutcome(
            query_id=query_id,
            bucket="EVALUATED",
            ndcg_at_k=round(ndcg, 8),
            reciprocal_rank=round(rr, 8),
            zone_coverage=round(coverage, 6),
            observed_zones=tuple(observed_zones),
        )

    def evaluate_dataset(
        self,
        cases: Sequence[dict[str, Any]],
        k: int = 5,
        required_zones: Sequence[str] | None = None,
    ) -> EvalAggregateReport:
        """Evaluate a full dataset while excluding empty/all-negative buckets from denominator."""
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        bucket_counts = {b: 0 for b in BUCKETS}
        bucket_ids: dict[str, list[str]] = {b: [] for b in BUCKETS}
        outcomes: list[QueryEvalOutcome] = []

        ndcg_sum = 0.0
        mrr_sum = 0.0
        cov_sum = 0.0
        scored = 0

        for case in cases:
            outcome = self.evaluate_query(case, k=k, required_zones=required_zones)
            outcomes.append(outcome)
            bucket_counts[outcome.bucket] += 1
            bucket_ids[outcome.bucket].append(outcome.query_id)
            if outcome.bucket in {"EVALUATED", "EMPTY_PREDICTIONS"}:
                scored += 1
                ndcg_sum += outcome.ndcg_at_k or 0.0
                mrr_sum += outcome.reciprocal_rank or 0.0
                cov_sum += outcome.zone_coverage

        if not cases:
            status = "EMPTY_DATASET"
        elif scored == 0:
            status = "NO_SCORABLE_QUERIES"
        else:
            status = "OK"

        mean_ndcg = round(ndcg_sum / scored, 8) if scored > 0 else 0.0
        mean_mrr = round(mrr_sum / scored, 8) if scored > 0 else 0.0
        mean_cov = round(cov_sum / scored, 6) if scored > 0 else 0.0

        return EvalAggregateReport(
            status=status,
            k=k,
            total_queries=len(cases),
            scored_queries=scored,
            mean_ndcg_at_k=mean_ndcg,
            mean_mrr=mean_mrr,
            mean_zone_coverage=mean_cov,
            bucket_counts=bucket_counts,
            bucket_query_ids=bucket_ids,
            per_query=tuple(outcomes),
        )
