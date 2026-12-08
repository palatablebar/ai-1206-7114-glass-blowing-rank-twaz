"""Data contracts for shifted LogSumExp glory-hole fine ranking and caching."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..furnace_calibration.contracts import CalibrationReceipt


@dataclass(frozen=True)
class SoftmaxCalibrationMetrics:
    """Numerical calibration and OOD diagnostic metrics for a ranked candidate batch."""

    temperature_tau: float
    log_sum_exp: float
    free_energy: float
    entropy: float
    max_prob: float
    ood_rejected: bool
    ood_reason: str
    threshold_applied: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "temperature_tau": self.temperature_tau,
            "log_sum_exp": self.log_sum_exp,
            "free_energy": self.free_energy,
            "entropy": self.entropy,
            "max_prob": self.max_prob,
            "ood_rejected": self.ood_rejected,
            "ood_reason": self.ood_reason,
            "threshold_applied": self.threshold_applied,
        }


@dataclass(frozen=True)
class RankedFurnaceCandidate:
    """Fine-ranked furnace slot with raw logit, calibrated probability, and rank."""

    rank: int
    slot_id: str
    furnace_id: str
    anneal_zone: str
    utility_logit: float
    calibrated_prob: float
    log_prob: float
    temp_fit_score: float
    technique_fit_score: float
    last_charge_min: int
    window_start_min: int
    window_end_min: int
    color_pot_hue: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "slot_id": self.slot_id,
            "furnace_id": self.furnace_id,
            "anneal_zone": self.anneal_zone,
            "utility_logit": self.utility_logit,
            "calibrated_prob": self.calibrated_prob,
            "log_prob": self.log_prob,
            "temp_fit_score": self.temp_fit_score,
            "technique_fit_score": self.technique_fit_score,
            "last_charge_min": self.last_charge_min,
            "window_start_min": self.window_start_min,
            "window_end_min": self.window_end_min,
            "color_pot_hue": self.color_pot_hue,
        }


@dataclass(frozen=True)
class GloryHoleRankReport:
    """Full fine-ranking output with cache state, calibration metrics, and receipt."""

    status: str
    config_hash: str
    cache_hit: bool
    calibration: SoftmaxCalibrationMetrics
    ranked_candidates: tuple[RankedFurnaceCandidate, ...]
    calibration_receipt: CalibrationReceipt | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "config_hash": self.config_hash,
            "cache_hit": self.cache_hit,
            "calibration": self.calibration.to_dict(),
            "ranked_candidates": [c.to_dict() for c in self.ranked_candidates],
            "calibration_receipt": (
                self.calibration_receipt.to_dict() if self.calibration_receipt is not None else None
            ),
        }
