"""Data contracts for gaffer request parsing and candidate furnace sanitization."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

CANONICAL_ZONES: tuple[str, ...] = (
    "borosilicate_high",
    "soda_lime_mid",
    "lead_crystal_low",
)

CANONICAL_TECHNIQUES: tuple[str, ...] = (
    "cased_overlay",
    "free_blown",
    "mold_blown",
    "cane_pulling",
)

ZONE_ALIAS_MAP: dict[str, str] = {
    "borosilicate_high": "borosilicate_high",
    "borosilicate": "borosilicate_high",
    "boro": "borosilicate_high",
    "硼硅高温": "borosilicate_high",
    "硼硅": "borosilicate_high",
    "高硼硅": "borosilicate_high",
    "soda_lime_mid": "soda_lime_mid",
    "soda_lime": "soda_lime_mid",
    "soda": "soda_lime_mid",
    "钠钙中温": "soda_lime_mid",
    "钠钙": "soda_lime_mid",
    "lead_crystal_low": "lead_crystal_low",
    "lead_crystal": "lead_crystal_low",
    "lead": "lead_crystal_low",
    "铅晶低温": "lead_crystal_low",
    "铅晶": "lead_crystal_low",
}

TECHNIQUE_ALIAS_MAP: dict[str, str] = {
    "cased_overlay": "cased_overlay",
    "cased": "cased_overlay",
    "overlay": "cased_overlay",
    "套料": "cased_overlay",
    "free_blown": "free_blown",
    "freeblown": "free_blown",
    "自由吹制": "free_blown",
    "吹制": "free_blown",
    "mold_blown": "mold_blown",
    "mold": "mold_blown",
    "模吹": "mold_blown",
    "cane_pulling": "cane_pulling",
    "cane": "cane_pulling",
    "拉丝": "cane_pulling",
}


@dataclass(frozen=True)
class GafferRequest:
    """Normalized workstation booking request from a glass blowing artist."""

    request_id: str
    gaffer_name: str
    crucible_temp_min_c: float
    crucible_temp_max_c: float
    required_kiln_type: str
    technique: str
    duration_minutes: int
    slot_start_min: int
    slot_end_min: int
    reference_time_min: int
    swapped_temp_bounds: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "gaffer_name": self.gaffer_name,
            "crucible_temp_min_c": self.crucible_temp_min_c,
            "crucible_temp_max_c": self.crucible_temp_max_c,
            "required_kiln_type": self.required_kiln_type,
            "technique": self.technique,
            "duration_minutes": self.duration_minutes,
            "slot_start_min": self.slot_start_min,
            "slot_end_min": self.slot_end_min,
            "reference_time_min": self.reference_time_min,
            "swapped_temp_bounds": self.swapped_temp_bounds,
        }


@dataclass(frozen=True)
class PreparedFurnaceSlot:
    """Validated and compatibility-annotated furnace slot candidate."""

    slot_id: str
    furnace_id: str
    glory_hole_temp_c: float
    crucible_temp_c: float
    anneal_zone: str
    supported_techniques: tuple[str, ...]
    bench_capacity: int
    thermal_stability: float
    residual_heat_kj: float
    raw_logit_prior: float
    window_start_min: int
    window_end_min: int
    last_charge_min: int
    color_pot_hue: str
    temp_fit_score: float
    kiln_match_score: float
    technique_fit_score: float
    duration_fit_score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "furnace_id": self.furnace_id,
            "glory_hole_temp_c": self.glory_hole_temp_c,
            "crucible_temp_c": self.crucible_temp_c,
            "anneal_zone": self.anneal_zone,
            "supported_techniques": list(self.supported_techniques),
            "bench_capacity": self.bench_capacity,
            "thermal_stability": self.thermal_stability,
            "residual_heat_kj": self.residual_heat_kj,
            "raw_logit_prior": self.raw_logit_prior,
            "window_start_min": self.window_start_min,
            "window_end_min": self.window_end_min,
            "last_charge_min": self.last_charge_min,
            "color_pot_hue": self.color_pot_hue,
            "temp_fit_score": self.temp_fit_score,
            "kiln_match_score": self.kiln_match_score,
            "technique_fit_score": self.technique_fit_score,
            "duration_fit_score": self.duration_fit_score,
        }


@dataclass(frozen=True)
class QuarantinedCandidate:
    """Rejected candidate slot with explicit validation reason code."""

    slot_id: str
    reason_code: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "reason_code": self.reason_code,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class ContextPrepReport:
    """Result of parsing a gaffer request and sanitizing all candidate furnace slots."""

    request: GafferRequest
    prepared_slots: tuple[PreparedFurnaceSlot, ...]
    quarantined: tuple[QuarantinedCandidate, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "request": self.request.to_dict(),
            "prepared_count": len(self.prepared_slots),
            "quarantined_count": len(self.quarantined),
            "prepared_slots": [s.to_dict() for s in self.prepared_slots],
            "quarantined": [q.to_dict() for q in self.quarantined],
        }
