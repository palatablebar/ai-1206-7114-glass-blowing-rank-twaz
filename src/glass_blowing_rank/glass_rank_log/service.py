"""SHA-256 hash-chained schedule ledger, config-hash cache, and atomic export."""

from __future__ import annotations

import hashlib
import os
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..furnace_wal_db import FurnaceWalDb, canonical_json
from .contracts import (
    ChainVerificationResult,
    JournalSnapshotView,
    ScheduleJournalEntry,
)

GENESIS_HASH = "0" * 64


def compute_entry_hash(
    *,
    entry_id: str,
    request_id: str,
    gaffer_name: str,
    config_hash: str,
    policy_version: int,
    selected_slot_ids: Sequence[str],
    zone_quotas: Mapping[str, int],
    blocked_slot_ids: Sequence[str],
    created_at: str,
    prev_hash: str,
) -> str:
    """Compute canonical SHA-256 digest linking an entry to prev_hash."""
    body = {
        "entry_id": entry_id,
        "request_id": request_id,
        "gaffer_name": gaffer_name,
        "config_hash": config_hash,
        "policy_version": int(policy_version),
        "selected_slot_ids": list(selected_slot_ids),
        "zone_quotas": {str(k): int(v) for k, v in zone_quotas.items()},
        "blocked_slot_ids": list(blocked_slot_ids),
        "created_at": created_at,
        "prev_hash": prev_hash,
    }
    return hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()


class GlassRankLogService:
    """Persists hash-chained schedule receipts and exports atomic JSON snapshots."""

    def __init__(self, db: FurnaceWalDb, config_hash: str = "default-unsealed") -> None:
        self.db = db
        self.active_config_hash = str(config_hash)
        self._view_cache: dict[str, JournalSnapshotView] = {}
        self.cache_hits = 0
        self.cache_misses = 0
        self.invalidations = 0

    def invalidate_for_config(self, new_config_hash: str) -> int:
        """Clear cached journal snapshots and rebind to the new config_hash."""
        evicted = len(self._view_cache)
        self._view_cache.clear()
        self.invalidations += 1
        self.active_config_hash = str(new_config_hash)
        return evicted

    def cache_stats(self) -> dict[str, Any]:
        """Return cache hit/miss and invalidation counters."""
        return {
            "active_config_hash": self.active_config_hash,
            "entries": len(self._view_cache),
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "invalidations": self.invalidations,
        }

    @staticmethod
    def _entry_from_row(row: Mapping[str, Any]) -> ScheduleJournalEntry:
        return ScheduleJournalEntry(
            seq_no=int(row["seq_no"]),
            entry_id=str(row["entry_id"]),
            request_id=str(row["request_id"]),
            gaffer_name=str(row["gaffer_name"]),
            config_hash=str(row["config_hash"]),
            policy_version=int(row["policy_version"]),
            selected_slot_ids=tuple(str(s) for s in row["selected_slot_ids"]),
            zone_quotas={str(k): int(v) for k, v in row["zone_quotas"].items()},
            blocked_slot_ids=tuple(str(b) for b in row["blocked_slot_ids"]),
            created_at=str(row["created_at"]),
            prev_hash=str(row["prev_hash"]),
            entry_hash=str(row["entry_hash"]),
        )

    def append_receipt(
        self,
        *,
        request_id: str,
        gaffer_name: str,
        config_hash: str,
        policy_version: int,
        selected_slot_ids: Sequence[str],
        zone_quotas: Mapping[str, int],
        blocked_slot_ids: Sequence[str] = (),
        created_at: str | None = None,
    ) -> ScheduleJournalEntry:
        """Append a hash-chained receipt (idempotent on request_id + config_hash)."""
        entry, _created = self.append_receipt_once(
            request_id=request_id,
            gaffer_name=gaffer_name,
            config_hash=config_hash,
            policy_version=policy_version,
            selected_slot_ids=selected_slot_ids,
            zone_quotas=zone_quotas,
            blocked_slot_ids=blocked_slot_ids,
            created_at=created_at,
        )
        return entry

    def append_receipt_once(
        self,
        *,
        request_id: str,
        gaffer_name: str,
        config_hash: str,
        policy_version: int,
        selected_slot_ids: Sequence[str],
        zone_quotas: Mapping[str, int],
        blocked_slot_ids: Sequence[str] = (),
        created_at: str | None = None,
    ) -> tuple[ScheduleJournalEntry, bool]:
        """Append a receipt unless (request_id, config_hash) was already recorded.

        Returns (entry, created). On a same-order same-version retry the
        originally persisted entry is returned with created=False, so the
        ledger never records the same scheduling decision twice.
        """
        ts = created_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        entry_id = f"JRN-{uuid.uuid4().hex[:12].upper()}"
        selected_tuple = tuple(str(s) for s in selected_slot_ids)
        blocked_tuple = tuple(str(b) for b in blocked_slot_ids)
        quotas_dict = {str(k): int(v) for k, v in zone_quotas.items()}

        def _hash(prev_hash: str) -> str:
            return compute_entry_hash(
                entry_id=entry_id,
                request_id=request_id,
                gaffer_name=gaffer_name,
                config_hash=config_hash,
                policy_version=policy_version,
                selected_slot_ids=selected_tuple,
                zone_quotas=quotas_dict,
                blocked_slot_ids=blocked_tuple,
                created_at=ts,
                prev_hash=prev_hash,
            )

        entry_fields = {
            "entry_id": entry_id,
            "request_id": request_id,
            "gaffer_name": gaffer_name,
            "config_hash": config_hash,
            "policy_version": int(policy_version),
            "selected_slot_ids": list(selected_tuple),
            "zone_quotas": quotas_dict,
            "blocked_slot_ids": list(blocked_tuple),
            "created_at": ts,
        }
        row, created = self.db.append_journal_entry_idempotent(
            request_id=request_id,
            config_hash=config_hash,
            entry_fields=entry_fields,
            hash_fn=_hash,
        )
        if created:
            self._view_cache.clear()
        return self._entry_from_row(row), created

    def _load_entries(self) -> list[ScheduleJournalEntry]:
        rows = self.db.fetch_journal_entries()
        return [
            ScheduleJournalEntry(
                seq_no=row["seq_no"],
                entry_id=row["entry_id"],
                request_id=row["request_id"],
                gaffer_name=row["gaffer_name"],
                config_hash=row["config_hash"],
                policy_version=row["policy_version"],
                selected_slot_ids=tuple(row["selected_slot_ids"]),
                zone_quotas=dict(row["zone_quotas"]),
                blocked_slot_ids=tuple(row["blocked_slot_ids"]),
                created_at=row["created_at"],
                prev_hash=row["prev_hash"],
                entry_hash=row["entry_hash"],
            )
            for row in rows
        ]

    def verify_entries(self, entries: Sequence[ScheduleJournalEntry]) -> ChainVerificationResult:
        """Verify continuity and cryptographic hash integrity across all journal links."""
        expected_prev = GENESIS_HASH
        for item in entries:
            if item.prev_hash != expected_prev:
                return ChainVerificationResult(
                    valid=False,
                    total_entries=len(entries),
                    head_hash=entries[-1].entry_hash if entries else GENESIS_HASH,
                    broken_seq_no=item.seq_no,
                    reason=f"prev_hash mismatch at seq {item.seq_no}",
                )
            recomputed = compute_entry_hash(
                entry_id=item.entry_id,
                request_id=item.request_id,
                gaffer_name=item.gaffer_name,
                config_hash=item.config_hash,
                policy_version=item.policy_version,
                selected_slot_ids=item.selected_slot_ids,
                zone_quotas=item.zone_quotas,
                blocked_slot_ids=item.blocked_slot_ids,
                created_at=item.created_at,
                prev_hash=item.prev_hash,
            )
            if recomputed != item.entry_hash:
                return ChainVerificationResult(
                    valid=False,
                    total_entries=len(entries),
                    head_hash=entries[-1].entry_hash if entries else GENESIS_HASH,
                    broken_seq_no=item.seq_no,
                    reason=f"entry_hash tamper detected at seq {item.seq_no}",
                )
            expected_prev = item.entry_hash

        return ChainVerificationResult(
            valid=True,
            total_entries=len(entries),
            head_hash=expected_prev,
            broken_seq_no=None,
            reason="CHAIN_VERIFIED" if entries else "EMPTY_CHAIN",
        )

    def get_chain_snapshot(self) -> JournalSnapshotView:
        """Return verified chain snapshot using config_hash-bound cache."""
        cached = self._view_cache.get(self.active_config_hash)
        if cached is not None:
            self.cache_hits += 1
            return JournalSnapshotView(
                config_hash=cached.config_hash,
                cache_hit=True,
                verification=cached.verification,
                entries=cached.entries,
            )
        self.cache_misses += 1
        entries = self._load_entries()
        verification = self.verify_entries(entries)
        view = JournalSnapshotView(
            config_hash=self.active_config_hash,
            cache_hit=False,
            verification=verification,
            entries=tuple(entries),
        )
        self._view_cache[self.active_config_hash] = view
        return view

    def export_chain_atomic(self, output_path: str | Path) -> dict[str, Any]:
        """Persist the verified ledger JSON atomically via temp file + fsync + os.replace."""
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        snapshot = self.get_chain_snapshot()
        payload = snapshot.to_dict()
        encoded = (canonical_json(payload) + "\n").encode("utf-8")

        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{target.name}.",
            suffix=".tmp",
            dir=str(target.parent),
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, target)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

        return {
            "exported_path": str(target),
            "bytes_written": len(encoded),
            "chain_valid": snapshot.verification.valid,
            "total_entries": snapshot.verification.total_entries,
            "head_hash": snapshot.verification.head_hash,
        }
