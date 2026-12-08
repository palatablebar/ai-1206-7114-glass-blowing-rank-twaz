"""Data contracts for offline furnace ranking evaluation and bucket accounting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

BUCKETS: tuple[str, ...] = (
    "EVALUATED",
    "EMPTY_RELEVANT_SET",
    "ALL_NEGATIVE_BUCKET",
    "EMPTY_PREDICTIONS",
)


@dataclass(frozen=True)
class QueryEvalOutcome:
    """Evaluation breakdown for a single gaffer ranking query."""

    query_id: str
    bucket: str
    ndcg_at_k: float | None
    reciprocal_rank: float | None
    zone_coverage: float
    observed_zones: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "bucket": self.bucket,
            "ndcg_at_k": self.ndcg_at_k,
            "reciprocal_rank": self.reciprocal_rank,
            "zone_coverage": self.zone_coverage,
            "observed_zones": list(self.observed_zones),
        }


@dataclass(frozen=True)
class EvalAggregateReport:
    """Aggregated offline ranking metrics with explicit zero-division bucket accounting."""

    status: str
    k: int
    total_queries: int
    scored_queries: int
    mean_ndcg_at_k: float
    mean_mrr: float
    mean_zone_coverage: float
    bucket_counts: dict[str, int]
    bucket_query_ids: dict[str, list[str]]
    per_query: tuple[QueryEvalOutcome, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "k": self.k,
            "total_queries": self.total_queries,
            "scored_queries": self.scored_queries,
            "mean_ndcg_at_k": self.mean_ndcg_at_k,
            "mean_mrr": self.mean_mrr,
            "mean_zone_coverage": self.mean_zone_coverage,
            "bucket_counts": dict(self.bucket_counts),
            "bucket_query_ids": {k: list(v) for k, v in self.bucket_query_ids.items()},
            "per_query": [q.to_dict() for q in self.per_query],
        }
