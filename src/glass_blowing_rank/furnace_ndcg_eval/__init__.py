"""Offline ranking evaluation for NDCG@k, MRR, and annealing zone coverage."""

from .contracts import (
    BUCKETS,
    EvalAggregateReport,
    QueryEvalOutcome,
)
from .service import (
    FurnaceNdcgEvalService,
    compute_dcg_at_k,
)

__all__ = [
    "BUCKETS",
    "EvalAggregateReport",
    "FurnaceNdcgEvalService",
    "QueryEvalOutcome",
    "compute_dcg_at_k",
]
