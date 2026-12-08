"""Self-calibrating free-energy threshold service with tamper-evident receipts.

Recent furnace verification (验炉) records drive a drift-sensitive tightening of
the policy free-energy threshold. Techniques with too few direct verification
records borrow the closest available calibration basis (furnace-level, then
technique-level, then zone-level) with a damped tightening so that a blanket
cut does not block rare-but-feasible techniques. Receipts are content-addressed
and bound to the active (config_hash, rule_version): any threshold-rule update
invalidates previously issued receipts immediately.
"""

from __future__ import annotations

import hashlib
import math
from datetime import datetime, timezone
from typing import Any, Sequence

from ..furnace_wal_db import FurnaceWalDb, canonical_json
from ..gaffer_ctx_prep.service import normalize_technique, normalize_zone
from .contracts import (
    BASIS_BORROWED_FURNACE,
    BASIS_BORROWED_TECHNIQUE,
    BASIS_BORROWED_ZONE,
    BASIS_DIRECT_TECHNIQUE,
    BASIS_FALLBACK_POLICY,
    BORROWED_BASIS_KINDS,
    DECISION_ADMITTED,
    DECISION_REJECTED_OOD,
    VERIFY_MALFORMED,
    VERIFY_STALE_CONFIG,
    VERIFY_STALE_RULE,
    VERIFY_TAMPERED,
    VERIFY_VALID,
    CalibrationBasis,
    CalibrationReceipt,
    CalibrationStateView,
    FurnaceDriftSummary,
    FurnaceVerificationRecord,
    ReceiptVerificationResult,
    VerificationIngestReport,
    VerificationRejection,
)

_TRUE_TOKENS = {"true", "1", "yes", "pass", "passed"}
_FALSE_TOKENS = {"false", "0", "no", "fail", "failed"}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def compute_receipt_hash(
    *,
    request_id: str,
    technique: str | None,
    anneal_zone: str | None,
    furnace_ids: Sequence[str],
    config_hash: str,
    rule_version: int,
    base_threshold: float,
    tighten_factor: float,
    effective_threshold: float,
    free_energy: float,
    decision: str,
    basis: CalibrationBasis,
) -> str:
    """Compute the canonical SHA-256 digest sealing one calibration receipt."""
    body = {
        "request_id": request_id,
        "technique": technique,
        "anneal_zone": anneal_zone,
        "furnace_ids": list(furnace_ids),
        "config_hash": config_hash,
        "rule_version": int(rule_version),
        "base_threshold": base_threshold,
        "tighten_factor": tighten_factor,
        "effective_threshold": effective_threshold,
        "free_energy": free_energy,
        "decision": decision,
        "basis": basis.to_dict(),
    }
    return hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()


class CalibrationRecordError(ValueError):
    """Raised when a furnace verification record fails validation."""

    def __init__(self, code: str, detail: str) -> None:
        self.code = code
        super().__init__(detail)


def _parse_finite_float(raw: Any, field_name: str) -> float:
    if raw is None or isinstance(raw, bool):
        raise CalibrationRecordError("NON_FINITE_METRIC", f"{field_name} is missing or boolean")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise CalibrationRecordError(
            "NON_FINITE_METRIC", f"{field_name} is not numeric: {raw!r}"
        ) from exc
    if not math.isfinite(val):
        raise CalibrationRecordError("NON_FINITE_METRIC", f"{field_name} must be finite, got {val}")
    return val


def _parse_passed(raw: Any) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)) and raw in (0, 1):
        return bool(raw)
    if isinstance(raw, str):
        token = raw.strip().lower()
        if token in _TRUE_TOKENS:
            return True
        if token in _FALSE_TOKENS:
            return False
    raise CalibrationRecordError("INVALID_PHYSICAL_VALUE", f"passed must be boolean-like, got {raw!r}")


class FurnaceCalibrationService:
    """Adjudicates free-energy thresholds from recent furnace verification drift."""

    def __init__(
        self,
        db: FurnaceWalDb | None = None,
        *,
        config_hash: str = "default-unsealed",
        rule_version: int = 1,
        base_ood_threshold: float = 18.0,
        recent_window_min: int = 240,
        min_direct_samples: int = 3,
        drift_reference_c: float = 25.0,
        drift_sensitivity: float = 1.0,
        failure_tighten_weight: float = 1.0,
        borrow_damping: float = 0.5,
        min_tighten_factor: float = 0.35,
    ) -> None:
        self._validate_params(
            base_ood_threshold=base_ood_threshold,
            recent_window_min=recent_window_min,
            min_direct_samples=min_direct_samples,
            drift_reference_c=drift_reference_c,
            drift_sensitivity=drift_sensitivity,
            failure_tighten_weight=failure_tighten_weight,
            borrow_damping=borrow_damping,
            min_tighten_factor=min_tighten_factor,
        )
        self.db = db
        self.active_config_hash = str(config_hash)
        self.rule_version = int(rule_version)
        self.base_ood_threshold = float(base_ood_threshold)
        self.recent_window_min = int(recent_window_min)
        self.min_direct_samples = int(min_direct_samples)
        self.drift_reference_c = float(drift_reference_c)
        self.drift_sensitivity = float(drift_sensitivity)
        self.failure_tighten_weight = float(failure_tighten_weight)
        self.borrow_damping = float(borrow_damping)
        self.min_tighten_factor = float(min_tighten_factor)
        self._mem_records: list[dict[str, Any]] = []
        self._receipt_registry: dict[str, CalibrationReceipt] = {}
        self.invalidations = 0

    @staticmethod
    def _validate_params(
        *,
        base_ood_threshold: float,
        recent_window_min: int,
        min_direct_samples: int,
        drift_reference_c: float,
        drift_sensitivity: float,
        failure_tighten_weight: float,
        borrow_damping: float,
        min_tighten_factor: float,
    ) -> None:
        if not math.isfinite(base_ood_threshold):
            raise ValueError(f"base_ood_threshold must be finite, got {base_ood_threshold}")
        if recent_window_min < 1:
            raise ValueError(f"recent_window_min must be >= 1, got {recent_window_min}")
        if min_direct_samples < 1:
            raise ValueError(f"min_direct_samples must be >= 1, got {min_direct_samples}")
        if drift_reference_c <= 0.0 or not math.isfinite(drift_reference_c):
            raise ValueError(f"drift_reference_c must be > 0, got {drift_reference_c}")
        if drift_sensitivity < 0.0 or not math.isfinite(drift_sensitivity):
            raise ValueError(f"drift_sensitivity must be >= 0, got {drift_sensitivity}")
        if failure_tighten_weight < 0.0 or not math.isfinite(failure_tighten_weight):
            raise ValueError(f"failure_tighten_weight must be >= 0, got {failure_tighten_weight}")
        if not (0.0 <= borrow_damping <= 1.0):
            raise ValueError(f"borrow_damping must be in [0, 1], got {borrow_damping}")
        if not (0.0 < min_tighten_factor <= 1.0):
            raise ValueError(f"min_tighten_factor must be in (0, 1], got {min_tighten_factor}")

    def bind_rule(
        self,
        config_hash: str,
        rule_version: int,
        *,
        base_ood_threshold: float | None = None,
        recent_window_min: int | None = None,
        min_direct_samples: int | None = None,
        drift_reference_c: float | None = None,
        drift_sensitivity: float | None = None,
        failure_tighten_weight: float | None = None,
        borrow_damping: float | None = None,
        min_tighten_factor: float | None = None,
    ) -> int:
        """Rebind to a new threshold-rule version, evicting every issued receipt.

        Returns the number of registry receipts invalidated. Rebinding to the
        identical (config_hash, rule_version, params) tuple is a no-op so that
        same-version retries keep their adjudication registry intact.
        """
        merged = {
            "base_ood_threshold": self.base_ood_threshold if base_ood_threshold is None else float(base_ood_threshold),
            "recent_window_min": self.recent_window_min if recent_window_min is None else int(recent_window_min),
            "min_direct_samples": self.min_direct_samples if min_direct_samples is None else int(min_direct_samples),
            "drift_reference_c": self.drift_reference_c if drift_reference_c is None else float(drift_reference_c),
            "drift_sensitivity": self.drift_sensitivity if drift_sensitivity is None else float(drift_sensitivity),
            "failure_tighten_weight": self.failure_tighten_weight if failure_tighten_weight is None else float(failure_tighten_weight),
            "borrow_damping": self.borrow_damping if borrow_damping is None else float(borrow_damping),
            "min_tighten_factor": self.min_tighten_factor if min_tighten_factor is None else float(min_tighten_factor),
        }
        self._validate_params(**merged)
        unchanged = (
            str(config_hash) == self.active_config_hash
            and int(rule_version) == self.rule_version
            and merged["base_ood_threshold"] == self.base_ood_threshold
            and merged["recent_window_min"] == self.recent_window_min
            and merged["min_direct_samples"] == self.min_direct_samples
            and merged["drift_reference_c"] == self.drift_reference_c
            and merged["drift_sensitivity"] == self.drift_sensitivity
            and merged["failure_tighten_weight"] == self.failure_tighten_weight
            and merged["borrow_damping"] == self.borrow_damping
            and merged["min_tighten_factor"] == self.min_tighten_factor
        )
        if unchanged:
            return 0
        evicted = len(self._receipt_registry)
        self._receipt_registry.clear()
        self.invalidations += 1
        self.active_config_hash = str(config_hash)
        self.rule_version = int(rule_version)
        self.base_ood_threshold = merged["base_ood_threshold"]
        self.recent_window_min = merged["recent_window_min"]
        self.min_direct_samples = merged["min_direct_samples"]
        self.drift_reference_c = merged["drift_reference_c"]
        self.drift_sensitivity = merged["drift_sensitivity"]
        self.failure_tighten_weight = merged["failure_tighten_weight"]
        self.borrow_damping = merged["borrow_damping"]
        self.min_tighten_factor = merged["min_tighten_factor"]
        return evicted

    def cache_stats(self) -> dict[str, Any]:
        """Return receipt-registry telemetry for invalidation audits."""
        return {
            "active_config_hash": self.active_config_hash,
            "rule_version": self.rule_version,
            "receipts_registered": len(self._receipt_registry),
            "invalidations": self.invalidations,
        }

    # ------------------------------------------------------------------
    # Verification record storage (SQLite-backed when a db is bound).
    # ------------------------------------------------------------------

    def _load_records(self) -> list[dict[str, Any]]:
        if self.db is not None:
            return self.db.fetch_verifications()
        return [dict(r) for r in self._mem_records]

    def _insert_record(self, record: dict[str, Any]) -> bool:
        if self.db is not None:
            row = {**record, "ingested_at": _utc_now_iso()}
            return self.db.insert_verification_if_absent(row)
        if any(r["record_id"] == record["record_id"] for r in self._mem_records):
            return False
        self._mem_records.append(dict(record))
        return True

    def _fetch_record(self, record_id: str) -> dict[str, Any] | None:
        if self.db is not None:
            return self.db.fetch_verification_by_id(record_id)
        return next((r for r in self._mem_records if r["record_id"] == record_id), None)

    @staticmethod
    def _record_content(record: dict[str, Any]) -> dict[str, Any]:
        return {
            "record_id": record["record_id"],
            "furnace_id": record["furnace_id"],
            "technique": record["technique"],
            "anneal_zone": record["anneal_zone"],
            "expected_temp_c": float(record["expected_temp_c"]),
            "observed_temp_c": float(record["observed_temp_c"]),
            "passed": bool(record["passed"]),
            "verified_at_min": int(record["verified_at_min"]),
        }

    def _normalize_record(self, raw: Any, idx: int) -> FurnaceVerificationRecord:
        if not isinstance(raw, dict):
            raise CalibrationRecordError("MALFORMED_RECORD", f"record #{idx} is not a JSON object")
        record_id = str(raw.get("record_id") or "").strip()
        furnace_id = str(raw.get("furnace_id") or "").strip()
        if not record_id or not furnace_id:
            raise CalibrationRecordError(
                "MISSING_IDENTIFIER", "record_id and furnace_id are required"
            )
        try:
            technique = normalize_technique(raw.get("technique"))
        except ValueError as exc:
            raise CalibrationRecordError("UNSUPPORTED_TECHNIQUE", str(exc)) from exc
        try:
            anneal_zone = normalize_zone(raw.get("anneal_zone"))
        except ValueError as exc:
            raise CalibrationRecordError("UNKNOWN_ZONE", str(exc)) from exc
        expected = _parse_finite_float(raw.get("expected_temp_c"), "expected_temp_c")
        observed = _parse_finite_float(raw.get("observed_temp_c"), "observed_temp_c")
        for name, val in (("expected_temp_c", expected), ("observed_temp_c", observed)):
            if val < 400.0 or val > 1800.0:
                raise CalibrationRecordError(
                    "INVALID_PHYSICAL_VALUE",
                    f"{name} out of physical glass range [400, 1800]: {val}",
                )
        verified_at = _parse_finite_float(raw.get("verified_at_min"), "verified_at_min")
        if not verified_at.is_integer() or verified_at < 0:
            raise CalibrationRecordError(
                "INVALID_PHYSICAL_VALUE", f"verified_at_min must be a non-negative integer, got {verified_at}"
            )
        return FurnaceVerificationRecord(
            record_id=record_id,
            furnace_id=furnace_id,
            technique=technique,
            anneal_zone=anneal_zone,
            expected_temp_c=expected,
            observed_temp_c=observed,
            passed=_parse_passed(raw.get("passed", True)),
            verified_at_min=int(verified_at),
        )

    def ingest_verifications(self, raw_records: Any) -> VerificationIngestReport:
        """Ingest verification records idempotently; duplicate record_ids never double-count."""
        if not isinstance(raw_records, list):
            raise ValueError("verification records payload must be a list")
        accepted = 0
        duplicates = 0
        rejected: list[VerificationRejection] = []
        for idx, raw in enumerate(raw_records):
            try:
                record = self._normalize_record(raw, idx)
            except CalibrationRecordError as exc:
                fallback_id = str(raw.get("record_id") or f"ROW-{idx}") if isinstance(raw, dict) else f"ROW-{idx}"
                rejected.append(VerificationRejection(fallback_id, exc.code, str(exc)))
                continue
            inserted = self._insert_record(record.to_dict())
            if inserted:
                accepted += 1
                continue
            existing = self._fetch_record(record.record_id)
            if existing is not None and self._record_content(existing) == self._record_content(record.to_dict()):
                duplicates += 1
            else:
                rejected.append(
                    VerificationRejection(
                        record.record_id,
                        "CONFLICTING_VERIFICATION_RECORD",
                        "record_id already stored with different content",
                    )
                )
        return VerificationIngestReport(
            accepted=accepted,
            duplicates=duplicates,
            rejected=tuple(rejected),
            total_records=len(self._load_records()),
        )

    # ------------------------------------------------------------------
    # Drift telemetry and threshold self-calibration.
    # ------------------------------------------------------------------

    def _recent_records(self) -> list[dict[str, Any]]:
        records = self._load_records()
        if not records:
            return []
        max_seen = max(int(r["verified_at_min"]) for r in records)
        cutoff = max_seen - self.recent_window_min
        return [r for r in records if int(r["verified_at_min"]) >= cutoff]

    @staticmethod
    def _summarize(kind: str, recs: list[dict[str, Any]], provenance: str) -> CalibrationBasis:
        drifts = [abs(float(r["observed_temp_c"]) - float(r["expected_temp_c"])) for r in recs]
        failures = sum(1 for r in recs if not bool(r["passed"]))
        mean_abs = math.fsum(drifts) / len(drifts) if drifts else 0.0
        return CalibrationBasis(
            basis_kind=kind,
            sample_count=len(recs),
            mean_abs_drift_c=mean_abs,
            failure_count=failures,
            source_record_ids=tuple(str(r["record_id"]) for r in recs),
            provenance=provenance,
        )

    def _select_basis(
        self,
        technique: str | None,
        furnace_ids: Sequence[str],
        anneal_zone: str | None,
    ) -> CalibrationBasis:
        """Pick the calibration basis, borrowing outward when direct records are sparse."""
        recent = self._recent_records()
        furnace_set = {str(f) for f in furnace_ids}

        if technique is not None and furnace_set:
            direct = [
                r
                for r in recent
                if r["technique"] == technique and r["furnace_id"] in furnace_set
            ]
            if len(direct) >= self.min_direct_samples:
                return self._summarize(
                    BASIS_DIRECT_TECHNIQUE,
                    direct,
                    f"direct verification records for technique '{technique}' on candidate furnaces",
                )

        if furnace_set:
            furnace_recs = [r for r in recent if r["furnace_id"] in furnace_set]
            if furnace_recs:
                return self._summarize(
                    BASIS_BORROWED_FURNACE,
                    furnace_recs,
                    "borrowed furnace-level records (technique lacks direct verification)",
                )

        if technique is not None:
            tech_recs = [r for r in recent if r["technique"] == technique]
            if tech_recs:
                return self._summarize(
                    BASIS_BORROWED_TECHNIQUE,
                    tech_recs,
                    f"borrowed records for technique '{technique}' observed on other furnaces",
                )

        if anneal_zone is not None:
            zone_recs = [r for r in recent if r["anneal_zone"] == anneal_zone]
            if zone_recs:
                return self._summarize(
                    BASIS_BORROWED_ZONE,
                    zone_recs,
                    f"borrowed records from anneal zone '{anneal_zone}'",
                )

        return CalibrationBasis(
            basis_kind=BASIS_FALLBACK_POLICY,
            sample_count=0,
            mean_abs_drift_c=0.0,
            failure_count=0,
            source_record_ids=(),
            provenance="no recent verification records; policy base threshold applies",
        )

    def _tighten_factor(self, basis: CalibrationBasis) -> float:
        """Map drift telemetry to a threshold multiplier in [min_tighten_factor, 1]."""
        if basis.basis_kind == BASIS_FALLBACK_POLICY or basis.sample_count == 0:
            return 1.0
        failure_rate = basis.failure_count / basis.sample_count
        raw = 1.0 / (
            1.0
            + self.drift_sensitivity * (basis.mean_abs_drift_c / self.drift_reference_c)
            + self.failure_tighten_weight * failure_rate
        )
        if basis.basis_kind in BORROWED_BASIS_KINDS:
            # Damped tightening: borrowed evidence softens the blanket cut so
            # record-sparse rare techniques are not blocked wholesale.
            raw = 1.0 - (1.0 - raw) * self.borrow_damping
        return min(1.0, max(self.min_tighten_factor, raw))

    # ------------------------------------------------------------------
    # Receipt issuance (idempotent) and verification.
    # ------------------------------------------------------------------

    def adjudicate(
        self,
        *,
        request_id: str,
        technique: str | None,
        anneal_zone: str | None,
        furnace_ids: Sequence[str],
        free_energy: float,
    ) -> CalibrationReceipt:
        """Issue a deterministic calibration receipt for one ranking adjudication.

        Repeating the same request under the same (config_hash, rule_version)
        returns the already-registered receipt unchanged, keeping adjudication
        consistent across retries.
        """
        if not math.isfinite(free_energy):
            raise ValueError(f"free_energy must be finite, got {free_energy}")
        req = str(request_id).strip() or "ANON-REQUEST"
        tech = str(technique) if technique else None
        zone = str(anneal_zone) if anneal_zone else None
        furnaces = tuple(sorted({str(f) for f in furnace_ids}))
        registry_material = {
            "request_id": req,
            "technique": tech,
            "anneal_zone": zone,
            "furnace_ids": list(furnaces),
            "free_energy": round(float(free_energy), 12),
            "config_hash": self.active_config_hash,
            "rule_version": self.rule_version,
        }
        registry_key = hashlib.sha256(
            canonical_json(registry_material).encode("utf-8")
        ).hexdigest()
        cached = self._receipt_registry.get(registry_key)
        if cached is not None:
            return cached

        basis = self._select_basis(tech, furnaces, zone)
        factor = self._tighten_factor(basis)
        effective = self.base_ood_threshold * factor
        energy = float(free_energy)
        decision = DECISION_REJECTED_OOD if energy > effective else DECISION_ADMITTED
        receipt_hash = compute_receipt_hash(
            request_id=req,
            technique=tech,
            anneal_zone=zone,
            furnace_ids=furnaces,
            config_hash=self.active_config_hash,
            rule_version=self.rule_version,
            base_threshold=self.base_ood_threshold,
            tighten_factor=factor,
            effective_threshold=effective,
            free_energy=energy,
            decision=decision,
            basis=basis,
        )
        receipt = CalibrationReceipt(
            receipt_id=f"RCP-{receipt_hash[:16].upper()}",
            request_id=req,
            technique=tech,
            anneal_zone=zone,
            furnace_ids=furnaces,
            config_hash=self.active_config_hash,
            rule_version=self.rule_version,
            base_threshold=self.base_ood_threshold,
            tighten_factor=factor,
            effective_threshold=effective,
            free_energy=energy,
            decision=decision,
            basis=basis,
            receipt_hash=receipt_hash,
        )
        self._receipt_registry[registry_key] = receipt
        return receipt

    def verify_receipt(self, receipt_payload: Any) -> ReceiptVerificationResult:
        """Verify a receipt's integrity and freshness against the active rule.

        Only receipts that are both untampered and bound to the active
        (config_hash, rule_version) verify VALID; receipts issued before a
        threshold-rule update fail immediately and cannot confirm furnace slots.
        """
        if not isinstance(receipt_payload, dict):
            return ReceiptVerificationResult(
                False, VERIFY_MALFORMED, None, None, "receipt must be a JSON object"
            )
        try:
            basis_raw = receipt_payload["basis"]
            basis = CalibrationBasis(
                basis_kind=str(basis_raw["basis_kind"]),
                sample_count=int(basis_raw["sample_count"]),
                mean_abs_drift_c=float(basis_raw["mean_abs_drift_c"]),
                failure_count=int(basis_raw["failure_count"]),
                source_record_ids=tuple(str(s) for s in basis_raw["source_record_ids"]),
                provenance=str(basis_raw["provenance"]),
            )
            fields = {
                "request_id": str(receipt_payload["request_id"]),
                "technique": receipt_payload["technique"],
                "anneal_zone": receipt_payload["anneal_zone"],
                "furnace_ids": tuple(str(f) for f in receipt_payload["furnace_ids"]),
                "config_hash": str(receipt_payload["config_hash"]),
                "rule_version": int(receipt_payload["rule_version"]),
                "base_threshold": float(receipt_payload["base_threshold"]),
                "tighten_factor": float(receipt_payload["tighten_factor"]),
                "effective_threshold": float(receipt_payload["effective_threshold"]),
                "free_energy": float(receipt_payload["free_energy"]),
                "decision": str(receipt_payload["decision"]),
                "basis": basis,
            }
            receipt_id = str(receipt_payload["receipt_id"])
            receipt_hash = str(receipt_payload["receipt_hash"])
        except (KeyError, TypeError, ValueError) as exc:
            return ReceiptVerificationResult(
                False, VERIFY_MALFORMED, None, None, f"receipt payload malformed: {exc}"
            )

        recomputed = compute_receipt_hash(**fields)
        if recomputed != receipt_hash or f"RCP-{recomputed[:16].upper()}" != receipt_id:
            return ReceiptVerificationResult(
                False,
                VERIFY_TAMPERED,
                receipt_id,
                fields["decision"],
                "receipt_hash or receipt_id does not match recomputed content digest",
            )
        if fields["rule_version"] != self.rule_version:
            return ReceiptVerificationResult(
                False,
                VERIFY_STALE_RULE,
                receipt_id,
                fields["decision"],
                f"receipt rule_version v{fields['rule_version']} != active v{self.rule_version}",
            )
        if fields["config_hash"] != self.active_config_hash:
            return ReceiptVerificationResult(
                False,
                VERIFY_STALE_CONFIG,
                receipt_id,
                fields["decision"],
                "receipt config_hash does not match the active policy config_hash",
            )
        return ReceiptVerificationResult(
            True, VERIFY_VALID, receipt_id, fields["decision"], "receipt valid for active calibration rule"
        )

    def get_state(self) -> CalibrationStateView:
        """Return active rule parameters plus per-furnace drift telemetry."""
        recent = self._recent_records()
        by_furnace: dict[str, list[dict[str, Any]]] = {}
        for rec in recent:
            by_furnace.setdefault(str(rec["furnace_id"]), []).append(rec)
        summaries: list[FurnaceDriftSummary] = []
        for furnace_id in sorted(by_furnace):
            recs = by_furnace[furnace_id]
            signed = [float(r["observed_temp_c"]) - float(r["expected_temp_c"]) for r in recs]
            summaries.append(
                FurnaceDriftSummary(
                    furnace_id=furnace_id,
                    sample_count=len(recs),
                    mean_abs_drift_c=math.fsum(abs(d) for d in signed) / len(signed),
                    mean_signed_drift_c=math.fsum(signed) / len(signed),
                    failure_count=sum(1 for r in recs if not bool(r["passed"])),
                    techniques=tuple(sorted({str(r["technique"]) for r in recs})),
                )
            )
        return CalibrationStateView(
            config_hash=self.active_config_hash,
            rule_version=self.rule_version,
            base_ood_threshold=self.base_ood_threshold,
            recent_window_min=self.recent_window_min,
            min_direct_samples=self.min_direct_samples,
            drift_reference_c=self.drift_reference_c,
            drift_sensitivity=self.drift_sensitivity,
            failure_tighten_weight=self.failure_tighten_weight,
            borrow_damping=self.borrow_damping,
            min_tighten_factor=self.min_tighten_factor,
            total_records=len(self._load_records()),
            recent_records=len(recent),
            furnace_drift=tuple(summaries),
            receipt_registry_size=len(self._receipt_registry),
        )
