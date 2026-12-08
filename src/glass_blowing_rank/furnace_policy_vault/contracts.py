"""Data contracts for versioned furnace ranking policies and cache broadcasts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class FurnacePolicySpec:
    """Validated furnace ranking, diversification, and skimming-decay policy."""

    policy_name: str
    temperature_tau: float
    welford_eps: float
    ood_energy_threshold: float
    total_seats: int
    window_size: int
    max_per_window: int
    max_consecutive: int
    diversity_penalty: float
    decay_lambda: float
    decay_alpha: float
    min_skim_buffer_min: int
    zone_weights: dict[str, float]
    feature_weights: dict[str, float]
    calibration_recent_window_min: int = 240
    calibration_min_direct_samples: int = 3
    calibration_drift_reference_c: float = 25.0
    calibration_drift_sensitivity: float = 1.0
    calibration_failure_tighten_weight: float = 1.0
    calibration_borrow_damping: float = 0.5
    calibration_min_tighten_factor: float = 0.35

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_name": self.policy_name,
            "temperature_tau": self.temperature_tau,
            "welford_eps": self.welford_eps,
            "ood_energy_threshold": self.ood_energy_threshold,
            "total_seats": self.total_seats,
            "window_size": self.window_size,
            "max_per_window": self.max_per_window,
            "max_consecutive": self.max_consecutive,
            "diversity_penalty": self.diversity_penalty,
            "decay_lambda": self.decay_lambda,
            "decay_alpha": self.decay_alpha,
            "min_skim_buffer_min": self.min_skim_buffer_min,
            "zone_weights": dict(self.zone_weights),
            "feature_weights": dict(self.feature_weights),
            "calibration_recent_window_min": self.calibration_recent_window_min,
            "calibration_min_direct_samples": self.calibration_min_direct_samples,
            "calibration_drift_reference_c": self.calibration_drift_reference_c,
            "calibration_drift_sensitivity": self.calibration_drift_sensitivity,
            "calibration_failure_tighten_weight": self.calibration_failure_tighten_weight,
            "calibration_borrow_damping": self.calibration_borrow_damping,
            "calibration_min_tighten_factor": self.calibration_min_tighten_factor,
        }


@dataclass(frozen=True)
class PolicyStateSnapshot:
    """Current active policy version and metadata stored in SQLite WAL."""

    version: int
    config_hash: str
    updated_at: str
    author: str
    reason: str
    policy: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "config_hash": self.config_hash,
            "updated_at": self.updated_at,
            "author": self.author,
            "reason": self.reason,
            "policy": dict(self.policy),
        }


@dataclass(frozen=True)
class PolicyMutationResult:
    """Audit outcome of a policy publish or rollback including cache invalidation targets."""

    action: str
    old_version: int
    new_version: int
    old_config_hash: str
    new_config_hash: str
    invalidated_targets: tuple[str, ...]
    evicted_counts: dict[str, int]
    policy: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "old_version": self.old_version,
            "new_version": self.new_version,
            "old_config_hash": self.old_config_hash,
            "new_config_hash": self.new_config_hash,
            "invalidated_targets": list(self.invalidated_targets),
            "evicted_counts": dict(self.evicted_counts),
            "policy": dict(self.policy),
        }
