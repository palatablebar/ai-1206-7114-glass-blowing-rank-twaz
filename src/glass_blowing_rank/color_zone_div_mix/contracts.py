"""Data contracts for annealing color-zone quota allocation and sliding-window mixing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class QuotaAllocationResult:
    """Conserved seat allocation across annealing color zones."""

    total_seats: int
    quotas: dict[str, int]
    exact_shares: dict[str, float]
    remainders: dict[str, float]
    conserved: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_seats": self.total_seats,
            "quotas": dict(self.quotas),
            "exact_shares": dict(self.exact_shares),
            "remainders": dict(self.remainders),
            "conserved": self.conserved,
        }


@dataclass(frozen=True)
class DiversifiedSlotItem:
    """Single selected slot after annealing color-zone diversification."""

    position: int
    slot_id: str
    furnace_id: str
    anneal_zone: str
    base_score: float
    diversified_score: float
    relaxed_window: bool
    window_zone_count: int
    consecutive_zone_count: int
    last_charge_min: int
    window_start_min: int
    window_end_min: int
    color_pot_hue: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "position": self.position,
            "slot_id": self.slot_id,
            "furnace_id": self.furnace_id,
            "anneal_zone": self.anneal_zone,
            "base_score": self.base_score,
            "diversified_score": self.diversified_score,
            "relaxed_window": self.relaxed_window,
            "window_zone_count": self.window_zone_count,
            "consecutive_zone_count": self.consecutive_zone_count,
            "last_charge_min": self.last_charge_min,
            "window_start_min": self.window_start_min,
            "window_end_min": self.window_end_min,
            "color_pot_hue": self.color_pot_hue,
        }


@dataclass(frozen=True)
class DiversifiedSchedule:
    """Final diversified furnace lineup with quota conservation and streak diagnostics."""

    status: str
    total_seats_requested: int
    total_seats_filled: int
    quota_allocation: QuotaAllocationResult
    actual_zone_counts: dict[str, int]
    max_consecutive_observed: int
    window_violations: int
    items: tuple[DiversifiedSlotItem, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "total_seats_requested": self.total_seats_requested,
            "total_seats_filled": self.total_seats_filled,
            "quota_allocation": self.quota_allocation.to_dict(),
            "actual_zone_counts": dict(self.actual_zone_counts),
            "max_consecutive_observed": self.max_consecutive_observed,
            "window_violations": self.window_violations,
            "items": [item.to_dict() for item in self.items],
        }
