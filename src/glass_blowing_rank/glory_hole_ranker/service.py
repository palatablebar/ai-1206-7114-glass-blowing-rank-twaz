"""Numerically stable shifted LogSumExp Softmax ranker with config-hash cache."""

from __future__ import annotations

import decimal
import hashlib
import json
import math
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from ..furnace_calibration.contracts import DECISION_REJECTED_OOD
from .contracts import (
    GloryHoleRankReport,
    RankedFurnaceCandidate,
    SoftmaxCalibrationMetrics,
)

if TYPE_CHECKING:
    from ..furnace_calibration.service import FurnaceCalibrationService


def shifted_logsumexp_softmax(
    logits: Sequence[float],
    temperature_tau: float = 1.0,
) -> tuple[float, list[float], list[float]]:
    """Compute (logsumexp, probabilities, log_probabilities) without exp overflow/underflow."""
    if temperature_tau <= 0.0 or not math.isfinite(temperature_tau):
        raise ValueError(f"temperature_tau must be positive finite, got {temperature_tau}")
    if not logits:
        raise ValueError("logits must be non-empty")

    scaled = [float(x) / temperature_tau for x in logits]
    for s in scaled:
        if not math.isfinite(s):
            raise ValueError(f"Non-finite scaled logit encountered: {s}")
    max_s = max(scaled)
    exp_shifted = [math.exp(s - max_s) for s in scaled]
    denom = math.fsum(exp_shifted)
    lse = max_s + math.log(denom)
    probs = [e / denom for e in exp_shifted]
    log_probs = [s - lse for s in scaled]
    return lse, probs, log_probs


def decimal_softmax_reference(
    logits: Sequence[float],
    temperature_tau: float = 1.0,
    precision: int = 60,
) -> tuple[float, list[float]]:
    """60-digit Decimal oracle for temperature-scaled LogSumExp and Softmax."""
    if not logits:
        return 0.0, []
    with decimal.localcontext() as ctx:
        ctx.prec = precision
        tau_d = decimal.Decimal(str(temperature_tau))
        scaled_d = [decimal.Decimal(str(x)) / tau_d for x in logits]
        max_d = max(scaled_d)
        exp_d = [(s - max_d).exp() for s in scaled_d]
        sum_d = sum(exp_d)
        lse_d = max_d + sum_d.ln()
        probs_d = [e / sum_d for e in exp_d]
        return float(lse_d), [float(p) for p in probs_d]


class GloryHoleRankerService:
    """Fine-ranks furnace slots using shifted LogSumExp and config-hash-bound caching."""

    DEFAULT_WEIGHTS: dict[str, float] = {
        "thermal_stability": 1.4,
        "residual_heat": 1.1,
        "temp_fit": 1.6,
        "technique_fit": 1.2,
        "prior_logit": 0.85,
    }

    def __init__(
        self,
        config_hash: str = "default-unsealed",
        temperature_tau: float = 1.25,
        ood_energy_threshold: float = 18.0,
        feature_weights: dict[str, float] | None = None,
        calibration_service: FurnaceCalibrationService | None = None,
    ) -> None:
        self.active_config_hash = str(config_hash)
        self.temperature_tau = float(temperature_tau)
        self.ood_energy_threshold = float(ood_energy_threshold)
        self.feature_weights = dict(feature_weights or self.DEFAULT_WEIGHTS)
        self._calibration = calibration_service
        self._cache: dict[tuple[str, str], GloryHoleRankReport] = {}
        self.cache_hits = 0
        self.cache_misses = 0
        self.invalidations = 0

    def attach_calibration_service(self, calibration_service: FurnaceCalibrationService) -> None:
        """Bind the verification-driven calibration service and flush stale rankings."""
        self._calibration = calibration_service
        self._cache.clear()
        self.invalidations += 1

    def invalidate_for_config(
        self,
        new_config_hash: str,
        temperature_tau: float | None = None,
        ood_energy_threshold: float | None = None,
        feature_weights: dict[str, float] | None = None,
    ) -> int:
        """Clear stale cached rankings and bind the ranker to the new config_hash."""
        evicted = len(self._cache)
        self._cache.clear()
        self.invalidations += 1
        self.active_config_hash = str(new_config_hash)
        if temperature_tau is not None:
            if temperature_tau <= 0.0 or not math.isfinite(temperature_tau):
                raise ValueError(f"Invalid temperature_tau: {temperature_tau}")
            self.temperature_tau = float(temperature_tau)
        if ood_energy_threshold is not None:
            self.ood_energy_threshold = float(ood_energy_threshold)
        if feature_weights is not None:
            self.feature_weights = dict(feature_weights)
        return evicted

    def cache_stats(self) -> dict[str, Any]:
        """Return cache telemetry for diagnostics and policy invalidation checks."""
        return {
            "active_config_hash": self.active_config_hash,
            "entries": len(self._cache),
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "invalidations": self.invalidations,
        }

    def _compute_utility_logit(
        self,
        cand: dict[str, Any],
        z_row: dict[str, float],
    ) -> float:
        w = self.feature_weights
        z_stab = float(z_row.get("thermal_stability", 0.0))
        z_heat = float(z_row.get("residual_heat_kj", 0.0))
        temp_fit = float(cand.get("temp_fit_score", 0.5))
        tech_fit = float(cand.get("technique_fit_score", 0.5))
        kiln_fit = float(cand.get("kiln_match_score", 0.5))
        prior = float(cand.get("raw_logit_prior", 0.0))
        return (
            w.get("thermal_stability", 1.4) * z_stab
            + w.get("residual_heat", 1.1) * z_heat
            + w.get("temp_fit", 1.6) * (temp_fit + 0.5 * kiln_fit)
            + w.get("technique_fit", 1.2) * tech_fit
            + w.get("prior_logit", 0.85) * prior
        )

    def _request_fingerprint(
        self,
        candidates: Sequence[dict[str, Any]],
        z_scores_by_slot: dict[str, dict[str, float]],
        direct_logits: Sequence[float] | None,
        request_context: Mapping[str, Any] | None,
    ) -> str:
        payload = {
            "tau": self.temperature_tau,
            "ood": self.ood_energy_threshold,
            "weights": self.feature_weights,
            "candidates": candidates,
            "z_scores": z_scores_by_slot,
            "direct_logits": list(direct_logits) if direct_logits is not None else None,
            "request_context": dict(request_context) if request_context else None,
            "calibration_rule_version": (
                self._calibration.rule_version if self._calibration is not None else None
            ),
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def rank(
        self,
        candidates: Sequence[dict[str, Any]],
        z_scores_by_slot: dict[str, dict[str, float]] | None = None,
        direct_logits: Sequence[float] | None = None,
        request_context: Mapping[str, Any] | None = None,
    ) -> GloryHoleRankReport:
        """Rank candidate furnace slots via shifted LogSumExp Softmax with config-hash cache.

        When a calibration service is bound, the OOD adjudication uses the
        self-calibrated effective threshold and the report carries a
        CalibrationReceipt. Rejected requests never enter candidate ranking.
        """
        z_map = z_scores_by_slot or {}
        if not candidates:
            empty_cal = SoftmaxCalibrationMetrics(
                temperature_tau=self.temperature_tau,
                log_sum_exp=0.0,
                free_energy=0.0,
                entropy=0.0,
                max_prob=0.0,
                ood_rejected=True,
                ood_reason="EMPTY_CANDIDATE_POOL",
                threshold_applied=self.ood_energy_threshold,
            )
            return GloryHoleRankReport(
                status="EMPTY_CANDIDATES",
                config_hash=self.active_config_hash,
                cache_hit=False,
                calibration=empty_cal,
                ranked_candidates=(),
                calibration_receipt=None,
            )

        fp = self._request_fingerprint(candidates, z_map, direct_logits, request_context)
        cache_key = (self.active_config_hash, fp)
        cached = self._cache.get(cache_key)
        if cached is not None:
            self.cache_hits += 1
            return GloryHoleRankReport(
                status=cached.status,
                config_hash=cached.config_hash,
                cache_hit=True,
                calibration=cached.calibration,
                ranked_candidates=cached.ranked_candidates,
                calibration_receipt=cached.calibration_receipt,
            )

        self.cache_misses += 1
        if direct_logits is not None:
            if len(direct_logits) != len(candidates):
                raise ValueError("direct_logits length must match candidates length")
            logits = [float(x) for x in direct_logits]
        else:
            logits = [
                self._compute_utility_logit(c, z_map.get(str(c["slot_id"]), {}))
                for c in candidates
            ]

        lse, probs, log_probs = shifted_logsumexp_softmax(logits, self.temperature_tau)
        free_energy = -self.temperature_tau * lse
        entropy = -math.fsum(p * lp for p, lp in zip(probs, log_probs) if p > 0.0)
        max_prob = max(probs)

        receipt = None
        if self._calibration is not None:
            ctx = dict(request_context or {})
            receipt = self._calibration.adjudicate(
                request_id=str(ctx.get("request_id") or f"ANON-{fp[:12].upper()}"),
                technique=ctx.get("technique"),
                anneal_zone=ctx.get("anneal_zone"),
                furnace_ids=[str(c.get("furnace_id", "UNKNOWN")) for c in candidates],
                free_energy=free_energy,
            )
            ood_rejected = receipt.decision == DECISION_REJECTED_OOD
            threshold_applied = receipt.effective_threshold
        else:
            ood_rejected = free_energy > self.ood_energy_threshold
            threshold_applied = self.ood_energy_threshold
        ood_reason = "HIGH_FREE_ENERGY_OOD" if ood_rejected else "IN_DISTRIBUTION"

        if ood_rejected:
            # Rejected requests are refused entry into candidate ranking.
            ranked: tuple[RankedFurnaceCandidate, ...] = ()
        else:
            scored = []
            for idx, cand in enumerate(candidates):
                scored.append(
                    {
                        "cand": cand,
                        "logit": logits[idx],
                        "prob": probs[idx],
                        "log_prob": log_probs[idx],
                    }
                )
            scored.sort(key=lambda item: (-item["logit"], str(item["cand"]["slot_id"])))

            ranked = tuple(
                RankedFurnaceCandidate(
                    rank=pos,
                    slot_id=str(item["cand"]["slot_id"]),
                    furnace_id=str(item["cand"].get("furnace_id", "UNKNOWN")),
                    anneal_zone=str(item["cand"].get("anneal_zone", "borosilicate_high")),
                    utility_logit=round(item["logit"], 8),
                    calibrated_prob=item["prob"],
                    log_prob=round(item["log_prob"], 8),
                    temp_fit_score=float(item["cand"].get("temp_fit_score", 0.5)),
                    technique_fit_score=float(item["cand"].get("technique_fit_score", 0.5)),
                    last_charge_min=int(item["cand"].get("last_charge_min", 0)),
                    window_start_min=int(item["cand"].get("window_start_min", 0)),
                    window_end_min=int(item["cand"].get("window_end_min", 60)),
                    color_pot_hue=str(item["cand"].get("color_pot_hue", "clear")),
                )
                for pos, item in enumerate(scored, start=1)
            )

        calibration = SoftmaxCalibrationMetrics(
            temperature_tau=self.temperature_tau,
            log_sum_exp=lse,
            free_energy=free_energy,
            entropy=entropy,
            max_prob=max_prob,
            ood_rejected=ood_rejected,
            ood_reason=ood_reason,
            threshold_applied=threshold_applied,
        )
        report = GloryHoleRankReport(
            status="OOD_REJECTED" if ood_rejected else "OK",
            config_hash=self.active_config_hash,
            cache_hit=False,
            calibration=calibration,
            ranked_candidates=ranked,
            calibration_receipt=receipt,
        )
        self._cache[cache_key] = report
        return report
