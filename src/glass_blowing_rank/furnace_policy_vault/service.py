"""Optimistic-locked furnace policy vault with downstream cache invalidation."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Callable

from ..furnace_wal_db import FurnaceWalDb
from ..glass_rank_log.service import GlassRankLogService
from ..glory_hole_ranker.service import GloryHoleRankerService
from ..skimming_age_rerank.service import SkimmingAgeRerankService
from .contracts import (
    FurnacePolicySpec,
    PolicyMutationResult,
    PolicyStateSnapshot,
)


class PolicyValidationError(ValueError):
    """Raised when a proposed furnace policy fails physical or mathematical constraints."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def validate_policy_dict(raw: dict[str, Any]) -> FurnacePolicySpec:
    """Validate and normalize a furnace ranking policy dictionary."""
    if not isinstance(raw, dict):
        raise PolicyValidationError("policy payload must be a JSON object")
    name = str(raw.get("policy_name", "")).strip()
    if not name:
        raise PolicyValidationError("policy_name is required")

    tau = float(raw.get("temperature_tau", 1.25))
    eps = float(raw.get("welford_eps", 1e-8))
    ood_thresh = float(raw.get("ood_energy_threshold", 18.0))
    total_seats = int(raw.get("total_seats", 6))
    window_size = int(raw.get("window_size", 3))
    max_per_window = int(raw.get("max_per_window", 1))
    max_consecutive = int(raw.get("max_consecutive", 1))
    div_penalty = float(raw.get("diversity_penalty", 0.15))
    decay_lambda = float(raw.get("decay_lambda", 0.008))
    decay_alpha = float(raw.get("decay_alpha", 0.35))
    min_buffer = int(raw.get("min_skim_buffer_min", 5))
    cal_recent_window = int(raw.get("calibration_recent_window_min", 240))
    cal_min_direct = int(raw.get("calibration_min_direct_samples", 3))
    cal_drift_ref = float(raw.get("calibration_drift_reference_c", 25.0))
    cal_sensitivity = float(raw.get("calibration_drift_sensitivity", 1.0))
    cal_failure_weight = float(raw.get("calibration_failure_tighten_weight", 1.0))
    cal_damping = float(raw.get("calibration_borrow_damping", 0.5))
    cal_min_factor = float(raw.get("calibration_min_tighten_factor", 0.35))

    if tau <= 0.0 or not math.isfinite(tau):
        raise PolicyValidationError(f"temperature_tau must be > 0, got {tau}")
    if eps <= 0.0 or not math.isfinite(eps):
        raise PolicyValidationError(f"welford_eps must be > 0, got {eps}")
    if not math.isfinite(ood_thresh):
        raise PolicyValidationError("ood_energy_threshold must be finite")
    if total_seats < 1 or window_size < 1 or max_per_window < 1 or max_consecutive < 1:
        raise PolicyValidationError("seat and sliding window bounds must be >= 1")
    if div_penalty < 0.0 or not math.isfinite(div_penalty):
        raise PolicyValidationError("diversity_penalty must be >= 0")
    if decay_lambda < 0.0 or not math.isfinite(decay_lambda):
        raise PolicyValidationError("decay_lambda must be >= 0")
    if not (0.0 <= decay_alpha <= 1.0):
        raise PolicyValidationError(f"decay_alpha must be in [0, 1], got {decay_alpha}")
    if min_buffer < 0:
        raise PolicyValidationError("min_skim_buffer_min must be >= 0")
    if cal_recent_window < 1:
        raise PolicyValidationError("calibration_recent_window_min must be >= 1")
    if cal_min_direct < 1:
        raise PolicyValidationError("calibration_min_direct_samples must be >= 1")
    if cal_drift_ref <= 0.0 or not math.isfinite(cal_drift_ref):
        raise PolicyValidationError(f"calibration_drift_reference_c must be > 0, got {cal_drift_ref}")
    if cal_sensitivity < 0.0 or not math.isfinite(cal_sensitivity):
        raise PolicyValidationError("calibration_drift_sensitivity must be >= 0")
    if cal_failure_weight < 0.0 or not math.isfinite(cal_failure_weight):
        raise PolicyValidationError("calibration_failure_tighten_weight must be >= 0")
    if not (0.0 <= cal_damping <= 1.0):
        raise PolicyValidationError(f"calibration_borrow_damping must be in [0, 1], got {cal_damping}")
    if not (0.0 < cal_min_factor <= 1.0):
        raise PolicyValidationError(
            f"calibration_min_tighten_factor must be in (0, 1], got {cal_min_factor}"
        )

    raw_zones = raw.get("zone_weights")
    if not isinstance(raw_zones, dict) or not raw_zones:
        raise PolicyValidationError("zone_weights must be a non-empty mapping")
    zone_weights: dict[str, float] = {}
    for k, v in raw_zones.items():
        val = float(v)
        if val < 0.0 or not math.isfinite(val):
            raise PolicyValidationError(f"zone_weights[{k}] must be >= 0")
        zone_weights[str(k)] = val
    if sum(zone_weights.values()) <= 0.0:
        raise PolicyValidationError("Sum of zone_weights must be > 0")

    raw_feats = raw.get("feature_weights") or {}
    if not isinstance(raw_feats, dict):
        raise PolicyValidationError("feature_weights must be a mapping")
    feature_weights = {str(k): float(v) for k, v in raw_feats.items()}

    return FurnacePolicySpec(
        policy_name=name,
        temperature_tau=tau,
        welford_eps=eps,
        ood_energy_threshold=ood_thresh,
        total_seats=total_seats,
        window_size=window_size,
        max_per_window=max_per_window,
        max_consecutive=max_consecutive,
        diversity_penalty=div_penalty,
        decay_lambda=decay_lambda,
        decay_alpha=decay_alpha,
        min_skim_buffer_min=min_buffer,
        zone_weights=zone_weights,
        feature_weights=feature_weights,
        calibration_recent_window_min=cal_recent_window,
        calibration_min_direct_samples=cal_min_direct,
        calibration_drift_reference_c=cal_drift_ref,
        calibration_drift_sensitivity=cal_sensitivity,
        calibration_failure_tighten_weight=cal_failure_weight,
        calibration_borrow_damping=cal_damping,
        calibration_min_tighten_factor=cal_min_factor,
    )


class FurnacePolicyVaultService:
    """Manages policy versions in WAL SQLite and broadcasts config_hash invalidations."""

    def __init__(
        self,
        db: FurnaceWalDb,
        initial_policy: dict[str, Any],
        ranker_service: GloryHoleRankerService | None = None,
        skimming_service: SkimmingAgeRerankService | None = None,
        journal_service: GlassRankLogService | None = None,
    ) -> None:
        self.db = db
        self._ranker = ranker_service
        self._skimming = skimming_service
        self._journal = journal_service
        self._extra_listeners: dict[str, Callable[[str, dict[str, Any]], int]] = {}

        spec = validate_policy_dict(initial_policy)
        seeded = self.db.seed_initial_policy(
            spec.to_dict(),
            author="system-bootstrap",
            reason="initial studio policy seed",
            timestamp=_utc_now_iso(),
        )
        self._broadcast_invalidation(seeded["config_hash"], seeded["policy"])

    def attach_downstream_targets(
        self,
        ranker_service: GloryHoleRankerService | None = None,
        skimming_service: SkimmingAgeRerankService | None = None,
        journal_service: GlassRankLogService | None = None,
    ) -> None:
        """Bind or replace the three downstream cache-bearing services and sync hash."""
        if ranker_service is not None:
            self._ranker = ranker_service
        if skimming_service is not None:
            self._skimming = skimming_service
        if journal_service is not None:
            self._journal = journal_service
        active = self.get_active_state()
        self._broadcast_invalidation(active.config_hash, active.policy)

    def register_listener(self, name: str, callback: Callable[[str, dict[str, Any]], int]) -> None:
        """Register an additional cache invalidation hook keyed by target name."""
        self._extra_listeners[name] = callback

    def _broadcast_invalidation(
        self, new_config_hash: str, policy: dict[str, Any]
    ) -> tuple[tuple[str, ...], dict[str, int]]:
        targets: list[str] = []
        evicted: dict[str, int] = {}

        if self._ranker is not None:
            cnt = self._ranker.invalidate_for_config(
                new_config_hash,
                temperature_tau=float(policy["temperature_tau"]),
                ood_energy_threshold=float(policy["ood_energy_threshold"]),
                feature_weights=policy.get("feature_weights"),
            )
            targets.append("glory_hole_ranker")
            evicted["glory_hole_ranker"] = cnt

        if self._skimming is not None:
            cnt = self._skimming.invalidate_for_config(
                new_config_hash,
                decay_lambda=float(policy["decay_lambda"]),
                decay_alpha=float(policy["decay_alpha"]),
                min_skim_buffer_min=int(policy["min_skim_buffer_min"]),
            )
            targets.append("skimming_age_rerank")
            evicted["skimming_age_rerank"] = cnt

        if self._journal is not None:
            cnt = self._journal.invalidate_for_config(new_config_hash)
            targets.append("glass_rank_log")
            evicted["glass_rank_log"] = cnt

        for name, cb in sorted(self._extra_listeners.items()):
            evicted[name] = int(cb(new_config_hash, policy))
            targets.append(name)

        return tuple(targets), evicted

    def get_active_state(self) -> PolicyStateSnapshot:
        """Fetch current active policy snapshot from SQLite."""
        row = self.db.fetch_active_policy_row()
        if row is None:
            raise RuntimeError("Policy vault is uninitialized")
        return PolicyStateSnapshot(
            version=row["version"],
            config_hash=row["config_hash"],
            updated_at=row["updated_at"],
            author=row["author"],
            reason=row["reason"],
            policy=row["policy"],
        )

    def get_history(self) -> list[dict[str, Any]]:
        """List all committed policy versions."""
        return self.db.fetch_policy_history()

    def publish_policy(
        self,
        new_policy: dict[str, Any],
        expected_version: int,
        author: str = "studio-lead",
        reason: str = "policy update",
    ) -> PolicyMutationResult:
        """Publish a new policy version atomically with optimistic lock and cache broadcast."""
        spec = validate_policy_dict(new_policy)
        committed = self.db.commit_policy_with_optimistic_lock(
            spec.to_dict(),
            expected_version=int(expected_version),
            author=str(author).strip() or "studio-lead",
            reason=str(reason).strip() or "policy update",
            timestamp=_utc_now_iso(),
        )
        targets, evicted = self._broadcast_invalidation(
            committed["new_config_hash"], committed["policy"]
        )
        return PolicyMutationResult(
            action="PUBLISH",
            old_version=committed["old_version"],
            new_version=committed["new_version"],
            old_config_hash=committed["old_config_hash"],
            new_config_hash=committed["new_config_hash"],
            invalidated_targets=targets,
            evicted_counts=evicted,
            policy=committed["policy"],
        )

    def rollback_policy(
        self,
        target_version: int,
        expected_version: int,
        author: str = "studio-lead",
        reason: str | None = None,
    ) -> PolicyMutationResult:
        """Roll back to a historical policy snapshot under a new monotonic version."""
        snapshot = self.db.fetch_version_snapshot(int(target_version))
        if snapshot is None:
            raise PolicyValidationError(f"Target policy version v{target_version} does not exist")
        rb_reason = reason or f"rollback to v{target_version}"
        committed = self.db.commit_policy_with_optimistic_lock(
            snapshot["policy"],
            expected_version=int(expected_version),
            author=str(author).strip() or "studio-lead",
            reason=rb_reason,
            timestamp=_utc_now_iso(),
        )
        targets, evicted = self._broadcast_invalidation(
            committed["new_config_hash"], committed["policy"]
        )
        return PolicyMutationResult(
            action="ROLLBACK",
            old_version=committed["old_version"],
            new_version=committed["new_version"],
            old_config_hash=committed["old_config_hash"],
            new_config_hash=committed["new_config_hash"],
            invalidated_targets=targets,
            evicted_counts=evicted,
            policy=committed["policy"],
        )
