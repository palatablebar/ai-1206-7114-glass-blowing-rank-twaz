"""Data contracts for Welford online furnace feature reduction and normalization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class WelfordFeatureStats:
    """Single-pass Welford summary statistics for one telemetry dimension."""

    feature_name: str
    count: int
    mean: float
    variance: float
    sample_variance: float
    std_dev: float
    min_value: float
    max_value: float
    eps: float
    is_constant: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_name": self.feature_name,
            "count": self.count,
            "mean": self.mean,
            "variance": self.variance,
            "sample_variance": self.sample_variance,
            "std_dev": self.std_dev,
            "min_value": self.min_value,
            "max_value": self.max_value,
            "eps": self.eps,
            "is_constant": self.is_constant,
        }


@dataclass(frozen=True)
class NormalizedSlotFeatures:
    """Standardized telemetry features for one furnace candidate slot."""

    slot_id: str
    z_scores: dict[str, float]
    rms_norm: float
    clipped_flags: dict[str, bool]

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "z_scores": dict(self.z_scores),
            "rms_norm": self.rms_norm,
            "clipped_flags": dict(self.clipped_flags),
        }


@dataclass(frozen=True)
class WelfordBatchReport:
    """Aggregated normalization output across all valid furnace candidates."""

    status: str
    eps: float
    feature_stats: dict[str, WelfordFeatureStats]
    normalized_rows: tuple[NormalizedSlotFeatures, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "eps": self.eps,
            "feature_stats": {k: v.to_dict() for k, v in self.feature_stats.items()},
            "normalized_rows": [r.to_dict() for r in self.normalized_rows],
        }
