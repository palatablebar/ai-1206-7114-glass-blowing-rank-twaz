"""Parsing, unit sanitization, and compatibility scoring for gaffer requests."""

from __future__ import annotations

import math
import re
from typing import Any

from .contracts import (
    ContextPrepReport,
    GafferRequest,
    PreparedFurnaceSlot,
    QuarantinedCandidate,
    TECHNIQUE_ALIAS_MAP,
    ZONE_ALIAS_MAP,
)

_UNIT_STRIP_RE = re.compile(r"(?:°\s*[cCfF]|℃|[cC]|kJ|kj|\s)+$")
_EMPTY_TOKENS = {"", "n/a", "na", "null", "none", "nan", "-"}


class RequestValidationError(ValueError):
    """Raised when a gaffer booking request itself is structurally invalid."""


def parse_clean_float(raw: Any, field_name: str) -> float:
    """Convert numeric or unit-suffixed string values to finite floats."""
    if raw is None or isinstance(raw, bool):
        raise ValueError(f"{field_name} is missing or boolean")
    if isinstance(raw, (int, float)):
        val = float(raw)
    elif isinstance(raw, str):
        cleaned = raw.strip().replace(",", "")
        if cleaned.lower() in _EMPTY_TOKENS:
            raise ValueError(f"{field_name} contains sentinel {raw!r}")
        cleaned = _UNIT_STRIP_RE.sub("", cleaned).strip()
        val = float(cleaned)
    else:
        raise ValueError(f"{field_name} has unsupported type {type(raw).__name__}")
    if not math.isfinite(val):
        raise ValueError(f"{field_name} must be finite, got {val}")
    return val


def parse_clean_int(raw: Any, field_name: str) -> int:
    """Convert numeric or integer-like strings to integer minutes/counts."""
    val = parse_clean_float(raw, field_name)
    if not val.is_integer():
        raise ValueError(f"{field_name} must be an integer, got {val}")
    return int(val)


def normalize_zone(raw_zone: Any) -> str:
    """Normalize Chinese or English annealing color-zone labels."""
    if not isinstance(raw_zone, str):
        raise ValueError(f"zone must be string, got {type(raw_zone).__name__}")
    key = raw_zone.strip().lower()
    if key in ZONE_ALIAS_MAP:
        return ZONE_ALIAS_MAP[key]
    raw_key = raw_zone.strip()
    if raw_key in ZONE_ALIAS_MAP:
        return ZONE_ALIAS_MAP[raw_key]
    raise ValueError(f"unknown annealing zone: {raw_zone!r}")


def normalize_technique(raw_tech: Any) -> str:
    """Normalize glass-blowing technique aliases into canonical keys."""
    if not isinstance(raw_tech, str):
        raise ValueError(f"technique must be string, got {type(raw_tech).__name__}")
    key = raw_tech.strip().lower()
    if key in TECHNIQUE_ALIAS_MAP:
        return TECHNIQUE_ALIAS_MAP[key]
    raw_key = raw_tech.strip()
    if raw_key in TECHNIQUE_ALIAS_MAP:
        return TECHNIQUE_ALIAS_MAP[raw_key]
    raise ValueError(f"unsupported glass-blowing technique: {raw_tech!r}")


class GafferContextPrepService:
    """Parses workstation booking requests and validates furnace candidate records."""

    def parse_request(self, raw_request: dict[str, Any]) -> GafferRequest:
        """Validate and normalize a gaffer workstation request dictionary."""
        if not isinstance(raw_request, dict):
            raise RequestValidationError("request payload must be a JSON object")
        request_id = str(raw_request.get("request_id", "")).strip()
        gaffer_name = str(raw_request.get("gaffer_name", "")).strip()
        if not request_id or not gaffer_name:
            raise RequestValidationError("request_id and gaffer_name are required")

        try:
            t_min = parse_clean_float(raw_request.get("crucible_temp_min_c"), "crucible_temp_min_c")
            t_max = parse_clean_float(raw_request.get("crucible_temp_max_c"), "crucible_temp_max_c")
            kiln_type = normalize_zone(raw_request.get("required_kiln_type"))
            technique = normalize_technique(raw_request.get("technique"))
            duration = parse_clean_int(raw_request.get("duration_minutes"), "duration_minutes")
            slot_start = parse_clean_int(raw_request.get("slot_start_min", 0), "slot_start_min")
            slot_end = parse_clean_int(
                raw_request.get("slot_end_min", slot_start + duration), "slot_end_min"
            )
            ref_time = parse_clean_int(raw_request.get("reference_time_min", slot_start), "reference_time_min")
        except ValueError as exc:
            raise RequestValidationError(str(exc)) from exc

        if duration <= 0:
            raise RequestValidationError(f"duration_minutes must be > 0, got {duration}")
        if slot_end <= slot_start:
            raise RequestValidationError(
                f"slot_end_min ({slot_end}) must exceed slot_start_min ({slot_start})"
            )
        if t_min < 400.0 or t_max < 400.0 or t_min > 1800.0 or t_max > 1800.0:
            raise RequestValidationError("crucible temperature bounds out of physical glass range [400, 1800]")

        swapped = False
        if t_min > t_max:
            t_min, t_max = t_max, t_min
            swapped = True

        return GafferRequest(
            request_id=request_id,
            gaffer_name=gaffer_name,
            crucible_temp_min_c=t_min,
            crucible_temp_max_c=t_max,
            required_kiln_type=kiln_type,
            technique=technique,
            duration_minutes=duration,
            slot_start_min=slot_start,
            slot_end_min=slot_end,
            reference_time_min=ref_time,
            swapped_temp_bounds=swapped,
        )

    def _compute_temp_fit(self, req: GafferRequest, crucible_temp_c: float) -> float:
        mid = 0.5 * (req.crucible_temp_min_c + req.crucible_temp_max_c)
        half_span = max(15.0, 0.5 * (req.crucible_temp_max_c - req.crucible_temp_min_c))
        dist = abs(crucible_temp_c - mid)
        if req.crucible_temp_min_c <= crucible_temp_c <= req.crucible_temp_max_c:
            return round(max(0.5, 1.0 - 0.5 * (dist / half_span)), 6)
        over = min(
            abs(crucible_temp_c - req.crucible_temp_min_c),
            abs(crucible_temp_c - req.crucible_temp_max_c),
        )
        return round(math.exp(-over / 60.0) * 0.5, 6)

    def _prepare_single_candidate(
        self, req: GafferRequest, raw: dict[str, Any], idx: int
    ) -> PreparedFurnaceSlot | QuarantinedCandidate:
        slot_id = str(raw.get("slot_id") or f"UNKNOWN-SLOT-{idx}").strip()
        if not raw.get("slot_id") or not str(raw.get("furnace_id", "")).strip():
            return QuarantinedCandidate(slot_id, "MISSING_IDENTIFIER", "slot_id or furnace_id is empty")
        furnace_id = str(raw["furnace_id"]).strip()

        try:
            anneal_zone = normalize_zone(raw.get("anneal_zone"))
        except ValueError as exc:
            return QuarantinedCandidate(slot_id, "UNKNOWN_ZONE", str(exc))

        raw_techs = raw.get("supported_techniques") or []
        if not isinstance(raw_techs, list) or not raw_techs:
            return QuarantinedCandidate(slot_id, "UNSUPPORTED_TECHNIQUE", "supported_techniques missing or empty")
        normalized_techs: list[str] = []
        for item in raw_techs:
            try:
                norm_t = normalize_technique(item)
            except ValueError as exc:
                return QuarantinedCandidate(slot_id, "UNSUPPORTED_TECHNIQUE", str(exc))
            if norm_t not in normalized_techs:
                normalized_techs.append(norm_t)

        try:
            glory_temp = parse_clean_float(raw.get("glory_hole_temp_c"), "glory_hole_temp_c")
            crucible_temp = parse_clean_float(raw.get("crucible_temp_c"), "crucible_temp_c")
            stability = parse_clean_float(raw.get("thermal_stability"), "thermal_stability")
            residual_kj = parse_clean_float(raw.get("residual_heat_kj"), "residual_heat_kj")
            prior_logit = parse_clean_float(raw.get("raw_logit_prior", 0.0), "raw_logit_prior")
            capacity = parse_clean_int(raw.get("bench_capacity", 1), "bench_capacity")
            win_start = parse_clean_int(raw.get("window_start_min"), "window_start_min")
            win_end = parse_clean_int(raw.get("window_end_min"), "window_end_min")
            last_charge = parse_clean_int(raw.get("last_charge_min", win_start), "last_charge_min")
        except ValueError as exc:
            return QuarantinedCandidate(slot_id, "NON_FINITE_METRIC", str(exc))

        if glory_temp <= 0 or crucible_temp <= 0 or capacity <= 0 or residual_kj < 0:
            return QuarantinedCandidate(slot_id, "INVALID_PHYSICAL_VALUE", "physical furnace metrics out of bounds")
        if win_end <= win_start:
            return QuarantinedCandidate(
                slot_id,
                "NEGATIVE_WINDOW",
                f"window_end_min ({win_end}) must exceed window_start_min ({win_start})",
            )

        temp_fit = self._compute_temp_fit(req, crucible_temp)
        kiln_fit = 1.0 if anneal_zone == req.required_kiln_type else 0.45
        tech_fit = 1.0 if req.technique in normalized_techs else 0.20
        available_dur = win_end - win_start
        duration_fit = min(1.0, available_dur / float(req.duration_minutes))

        return PreparedFurnaceSlot(
            slot_id=slot_id,
            furnace_id=furnace_id,
            glory_hole_temp_c=glory_temp,
            crucible_temp_c=crucible_temp,
            anneal_zone=anneal_zone,
            supported_techniques=tuple(normalized_techs),
            bench_capacity=capacity,
            thermal_stability=stability,
            residual_heat_kj=residual_kj,
            raw_logit_prior=prior_logit,
            window_start_min=win_start,
            window_end_min=win_end,
            last_charge_min=last_charge,
            color_pot_hue=str(raw.get("color_pot_hue", "clear")).strip() or "clear",
            temp_fit_score=temp_fit,
            kiln_match_score=kiln_fit,
            technique_fit_score=tech_fit,
            duration_fit_score=round(duration_fit, 6),
        )

    def prepare(
        self, raw_request: dict[str, Any], raw_candidates: list[dict[str, Any]]
    ) -> ContextPrepReport:
        """Parse request and split candidates into prepared slots and quarantined errors."""
        if not isinstance(raw_candidates, list):
            raise RequestValidationError("candidates must be a list")
        req = self.parse_request(raw_request)
        prepared: list[PreparedFurnaceSlot] = []
        quarantined: list[QuarantinedCandidate] = []
        for idx, raw_cand in enumerate(raw_candidates):
            if not isinstance(raw_cand, dict):
                quarantined.append(
                    QuarantinedCandidate(f"ROW-{idx}", "MALFORMED_RECORD", "candidate row is not an object")
                )
                continue
            outcome = self._prepare_single_candidate(req, raw_cand, idx)
            if isinstance(outcome, PreparedFurnaceSlot):
                prepared.append(outcome)
            else:
                quarantined.append(outcome)
        return ContextPrepReport(
            request=req,
            prepared_slots=tuple(prepared),
            quarantined=tuple(quarantined),
        )
