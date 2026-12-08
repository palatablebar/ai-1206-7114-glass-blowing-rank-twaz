"""Data contracts for tamper-evident SHA-256 schedule ledger entries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ScheduleJournalEntry:
    """Immutable hash-chained receipt for one furnace slot scheduling decision."""

    seq_no: int
    entry_id: str
    request_id: str
    gaffer_name: str
    config_hash: str
    policy_version: int
    selected_slot_ids: tuple[str, ...]
    zone_quotas: dict[str, int]
    blocked_slot_ids: tuple[str, ...]
    created_at: str
    prev_hash: str
    entry_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq_no": self.seq_no,
            "entry_id": self.entry_id,
            "request_id": self.request_id,
            "gaffer_name": self.gaffer_name,
            "config_hash": self.config_hash,
            "policy_version": self.policy_version,
            "selected_slot_ids": list(self.selected_slot_ids),
            "zone_quotas": dict(self.zone_quotas),
            "blocked_slot_ids": list(self.blocked_slot_ids),
            "created_at": self.created_at,
            "prev_hash": self.prev_hash,
            "entry_hash": self.entry_hash,
        }


@dataclass(frozen=True)
class ChainVerificationResult:
    """Outcome of recomputing and validating every link in the journal chain."""

    valid: bool
    total_entries: int
    head_hash: str
    broken_seq_no: int | None
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "total_entries": self.total_entries,
            "head_hash": self.head_hash,
            "broken_seq_no": self.broken_seq_no,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class JournalSnapshotView:
    """Cached chain view bound to the active policy config_hash."""

    config_hash: str
    cache_hit: bool
    verification: ChainVerificationResult
    entries: tuple[ScheduleJournalEntry, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_hash": self.config_hash,
            "cache_hit": self.cache_hit,
            "verification": self.verification.to_dict(),
            "entries": [e.to_dict() for e in self.entries],
        }
