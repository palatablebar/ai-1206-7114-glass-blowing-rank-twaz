"""Data contracts for verification-driven calibration receipts and drift telemetry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# Adjudication decisions stamped on every calibration receipt.
DECISION_ADMITTED = "ADMITTED"
DECISION_REJECTED_OOD = "REJECTED_OOD"

# Calibration basis kinds, listed in strict borrowing precedence order. When a
# technique lacks sufficient direct verification records the system walks this
# list and borrows the first available calibration basis.
BASIS_DIRECT_TECHNIQUE = "DIRECT_TECHNIQUE_RECORDS"
BASIS_BORROWED_FURNACE = "BORROWED_FURNACE_RECORDS"
BASIS_BORROWED_TECHNIQUE = "BORROWED_TECHNIQUE_RECORDS"
BASIS_BORROWED_ZONE = "BORROWED_ZONE_RECORDS"
BASIS_FALLBACK_POLICY = "FALLBACK_POLICY_BASE"

BORROWED_BASIS_KINDS: tuple[str, ...] = (
    BASIS_BORROWED_FURNACE,
    BASIS_BORROWED_TECHNIQUE,
    BASIS_BORROWED_ZONE,
)

# Receipt verification reason codes.
VERIFY_VALID = "VALID"
VERIFY_MALFORMED = "MALFORMED_RECEIPT"
VERIFY_TAMPERED = "TAMPERED_RECEIPT_HASH"
VERIFY_STALE_RULE = "STALE_RULE_VERSION"
VERIFY_STALE_CONFIG = "STALE_CONFIG_HASH"


@dataclass(frozen=True)
class FurnaceVerificationRecord:
    """One furnace verification (验炉) observation feeding threshold self-calibration."""

    record_id: str
    furnace_id: str
    technique: str
    anneal_zone: str
    expected_temp_c: float
    observed_temp_c: float
    passed: bool
    verified_at_min: int

    @property
    def drift_c(self) -> float:
        """Signed temperature drift: observed minus expected."""
        return self.observed_temp_c - self.expected_temp_c

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "furnace_id": self.furnace_id,
            "technique": self.technique,
            "anneal_zone": self.anneal_zone,
            "expected_temp_c": self.expected_temp_c,
            "observed_temp_c": self.observed_temp_c,
            "passed": self.passed,
            "verified_at_min": self.verified_at_min,
        }


@dataclass(frozen=True)
class VerificationRejection:
    """A refused verification record with explicit reason code."""

    record_id: str
    reason_code: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "reason_code": self.reason_code,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class VerificationIngestReport:
    """Idempotent ingestion summary for a batch of furnace verification records."""

    accepted: int
    duplicates: int
    rejected: tuple[VerificationRejection, ...]
    total_records: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "duplicates": self.duplicates,
            "rejected": [r.to_dict() for r in self.rejected],
            "total_records": self.total_records,
        }


@dataclass(frozen=True)
class CalibrationBasis:
    """The verification-record basis backing one adjudicated threshold."""

    basis_kind: str
    sample_count: int
    mean_abs_drift_c: float
    failure_count: int
    source_record_ids: tuple[str, ...]
    provenance: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "basis_kind": self.basis_kind,
            "sample_count": self.sample_count,
            "mean_abs_drift_c": self.mean_abs_drift_c,
            "failure_count": self.failure_count,
            "source_record_ids": list(self.source_record_ids),
            "provenance": self.provenance,
        }


@dataclass(frozen=True)
class CalibrationReceipt:
    """Tamper-evident adjudication receipt bound to a calibration rule version."""

    receipt_id: str
    request_id: str
    technique: str | None
    anneal_zone: str | None
    furnace_ids: tuple[str, ...]
    config_hash: str
    rule_version: int
    base_threshold: float
    tighten_factor: float
    effective_threshold: float
    free_energy: float
    decision: str
    basis: CalibrationBasis
    receipt_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "receipt_id": self.receipt_id,
            "request_id": self.request_id,
            "technique": self.technique,
            "anneal_zone": self.anneal_zone,
            "furnace_ids": list(self.furnace_ids),
            "config_hash": self.config_hash,
            "rule_version": self.rule_version,
            "base_threshold": self.base_threshold,
            "tighten_factor": self.tighten_factor,
            "effective_threshold": self.effective_threshold,
            "free_energy": self.free_energy,
            "decision": self.decision,
            "basis": self.basis.to_dict(),
            "receipt_hash": self.receipt_hash,
        }


@dataclass(frozen=True)
class ReceiptVerificationResult:
    """Outcome of verifying a calibration receipt against the active rule."""

    valid: bool
    reason_code: str
    receipt_id: str | None
    decision: str | None
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "reason_code": self.reason_code,
            "receipt_id": self.receipt_id,
            "decision": self.decision,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class FurnaceDriftSummary:
    """Per-furnace drift telemetry aggregated over the recent verification window."""

    furnace_id: str
    sample_count: int
    mean_abs_drift_c: float
    mean_signed_drift_c: float
    failure_count: int
    techniques: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "furnace_id": self.furnace_id,
            "sample_count": self.sample_count,
            "mean_abs_drift_c": self.mean_abs_drift_c,
            "mean_signed_drift_c": self.mean_signed_drift_c,
            "failure_count": self.failure_count,
            "techniques": list(self.techniques),
        }


@dataclass(frozen=True)
class CalibrationStateView:
    """Active calibration rule parameters, drift telemetry, and registry size."""

    config_hash: str
    rule_version: int
    base_ood_threshold: float
    recent_window_min: int
    min_direct_samples: int
    drift_reference_c: float
    drift_sensitivity: float
    failure_tighten_weight: float
    borrow_damping: float
    min_tighten_factor: float
    total_records: int
    recent_records: int
    furnace_drift: tuple[FurnaceDriftSummary, ...]
    receipt_registry_size: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_hash": self.config_hash,
            "rule_version": self.rule_version,
            "base_ood_threshold": self.base_ood_threshold,
            "recent_window_min": self.recent_window_min,
            "min_direct_samples": self.min_direct_samples,
            "drift_reference_c": self.drift_reference_c,
            "drift_sensitivity": self.drift_sensitivity,
            "failure_tighten_weight": self.failure_tighten_weight,
            "borrow_damping": self.borrow_damping,
            "min_tighten_factor": self.min_tighten_factor,
            "total_records": self.total_records,
            "recent_records": self.recent_records,
            "furnace_drift": [f.to_dict() for f in self.furnace_drift],
            "receipt_registry_size": self.receipt_registry_size,
        }
