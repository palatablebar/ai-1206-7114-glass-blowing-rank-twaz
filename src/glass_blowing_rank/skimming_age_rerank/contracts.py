"""Data contracts for half-open skimming windows and residual-heat decay reranking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SkimmingWindow:
    """Half-open [start_min, end_min) furnace skimming or cullet-charging window."""

    window_id: str
    furnace_id: str
    start_min: int
    end_min: int
    operation: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_id": self.window_id,
            "furnace_id": self.furnace_id,
            "start_min": self.start_min,
            "end_min": self.end_min,
            "operation": self.operation,
        }


@dataclass(frozen=True)
class InvalidMaintenanceWindow:
    """Quarantined degenerate or inverted maintenance interval."""

    window_id: str
    furnace_id: str
    start_min: int
    end_min: int
    reason_code: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_id": self.window_id,
            "furnace_id": self.furnace_id,
            "start_min": self.start_min,
            "end_min": self.end_min,
            "reason_code": self.reason_code,
        }


@dataclass(frozen=True)
class BlockedSkimmingSlot:
    """Furnace slot rejected due to overlap with a half-open skimming window."""

    slot_id: str
    furnace_id: str
    slot_window: tuple[int, int]
    conflict_window_id: str
    conflict_interval: tuple[int, int]
    overlap_minutes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "furnace_id": self.furnace_id,
            "slot_window": list(self.slot_window),
            "conflict_window_id": self.conflict_window_id,
            "conflict_interval": list(self.conflict_interval),
            "overlap_minutes": self.overlap_minutes,
        }


@dataclass(frozen=True)
class RerankedFurnaceSlot:
    """Surviving slot weighted by residual-heat age decay."""

    rank: int
    slot_id: str
    furnace_id: str
    anneal_zone: str
    base_score: float
    age_minutes: float
    decay_factor: float
    minutes_to_next_skim: int | None
    final_score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "slot_id": self.slot_id,
            "furnace_id": self.furnace_id,
            "anneal_zone": self.anneal_zone,
            "base_score": self.base_score,
            "age_minutes": self.age_minutes,
            "decay_factor": self.decay_factor,
            "minutes_to_next_skim": self.minutes_to_next_skim,
            "final_score": self.final_score,
        }


@dataclass(frozen=True)
class SkimmingRerankReport:
    """Single-request skimming exclusion and residual-heat decay rerank output."""

    status: str
    config_hash: str
    cache_hit: bool
    surviving_slots: tuple[RerankedFurnaceSlot, ...]
    blocked_slots: tuple[BlockedSkimmingSlot, ...]
    invalid_windows: tuple[InvalidMaintenanceWindow, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "config_hash": self.config_hash,
            "cache_hit": self.cache_hit,
            "surviving_slots": [s.to_dict() for s in self.surviving_slots],
            "blocked_slots": [b.to_dict() for b in self.blocked_slots],
            "invalid_windows": [w.to_dict() for w in self.invalid_windows],
        }


@dataclass(frozen=True)
class BatchRerankItemResult:
    """Per-request result inside a padded mixed-length batch rerank execution."""

    batch_index: int
    original_length: int
    padded_width: int
    report: SkimmingRerankReport

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_index": self.batch_index,
            "original_length": self.original_length,
            "padded_width": self.padded_width,
            "report": self.report.to_dict(),
        }
