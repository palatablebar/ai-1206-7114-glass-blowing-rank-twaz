"""Largest-remainder quota conservation and sliding-window color-zone diversification."""

from __future__ import annotations

import decimal
from typing import Any, Mapping, Sequence

from .contracts import (
    DiversifiedSchedule,
    DiversifiedSlotItem,
    QuotaAllocationResult,
)


def allocate_quotas_largest_remainder(
    total_seats: int,
    zone_weights: Mapping[str, float],
    supply_caps: Mapping[str, int] | None = None,
) -> QuotaAllocationResult:
    """Allocate integer seats summing exactly to effective total via Hamilton method."""
    if total_seats < 0:
        raise ValueError(f"total_seats must be >= 0, got {total_seats}")
    if not zone_weights:
        raise ValueError("zone_weights must be non-empty")

    with decimal.localcontext() as ctx:
        ctx.prec = 28
        dec_weights: dict[str, decimal.Decimal] = {}
        for zone, weight in zone_weights.items():
            dw = decimal.Decimal(str(weight))
            if dw < 0:
                raise ValueError(f"Zone weight for {zone} must be >= 0, got {weight}")
            dec_weights[str(zone)] = dw

        weight_sum = sum(dec_weights.values())
        if weight_sum <= 0:
            raise ValueError("Sum of zone_weights must be positive")

        if supply_caps is not None:
            total_supply = sum(max(0, int(supply_caps.get(z, 0))) for z in dec_weights)
            effective_total = min(total_seats, total_supply)
        else:
            effective_total = total_seats

        if effective_total == 0:
            zeros = {z: 0 for z in dec_weights}
            shares = {z: float(w / weight_sum) for z, w in dec_weights.items()}
            rems = {z: 0.0 for z in dec_weights}
            return QuotaAllocationResult(
                total_seats=0,
                quotas=zeros,
                exact_shares=shares,
                remainders=rems,
                conserved=True,
            )

        exact_quotas: dict[str, decimal.Decimal] = {}
        floors: dict[str, int] = {}
        remainders_dec: dict[str, decimal.Decimal] = {}
        shares_float: dict[str, float] = {}

        for z, w in dec_weights.items():
            share = w / weight_sum
            shares_float[z] = float(share)
            exact = share * decimal.Decimal(effective_total)
            cap = int(supply_caps.get(z, effective_total)) if supply_caps is not None else effective_total
            cap = max(0, cap)
            raw_floor = int(exact.to_integral_value(rounding=decimal.ROUND_FLOOR))
            bounded_floor = min(raw_floor, cap)
            floors[z] = bounded_floor
            exact_quotas[z] = exact
            remainders_dec[z] = exact - decimal.Decimal(bounded_floor)

        deficit = effective_total - sum(floors.values())
        if deficit > 0:
            eligible = [
                z
                for z in dec_weights
                if supply_caps is None or floors[z] < max(0, int(supply_caps.get(z, 0)))
            ]
            eligible.sort(
                key=lambda z: (-remainders_dec[z], -dec_weights[z], z)
            )
            idx = 0
            while deficit > 0 and eligible:
                z = eligible[idx % len(eligible)]
                cap = int(supply_caps.get(z, effective_total)) if supply_caps is not None else effective_total
                if floors[z] < max(0, cap):
                    floors[z] += 1
                    deficit -= 1
                else:
                    eligible = [e for e in eligible if e != z]
                    if not eligible:
                        break
                    idx = 0
                    continue
                idx += 1

        assert sum(floors.values()) == effective_total, "Largest-remainder quota conservation violated"
        return QuotaAllocationResult(
            total_seats=effective_total,
            quotas=floors,
            exact_shares=shares_float,
            remainders={z: float(remainders_dec[z]) for z in dec_weights},
            conserved=(sum(floors.values()) == effective_total),
        )


class ColorZoneDivMixService:
    """Applies conserved zone quotas and sliding-window zone anti-streak mixing."""

    DEFAULT_ZONE_WEIGHTS: dict[str, float] = {
        "borosilicate_high": 0.45,
        "soda_lime_mid": 0.35,
        "lead_crystal_low": 0.20,
    }

    def __init__(
        self,
        window_size: int = 3,
        max_per_window: int = 1,
        max_consecutive: int = 1,
        diversity_penalty: float = 0.15,
        zone_weights: Mapping[str, float] | None = None,
    ) -> None:
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")
        if max_per_window < 1:
            raise ValueError(f"max_per_window must be >= 1, got {max_per_window}")
        if max_consecutive < 1:
            raise ValueError(f"max_consecutive must be >= 1, got {max_consecutive}")
        self.window_size = int(window_size)
        self.max_per_window = int(max_per_window)
        self.max_consecutive = int(max_consecutive)
        self.diversity_penalty = float(diversity_penalty)
        self.zone_weights = dict(zone_weights or self.DEFAULT_ZONE_WEIGHTS)

    def _base_score(self, cand: dict[str, Any]) -> float:
        if "utility_logit" in cand:
            return float(cand["utility_logit"])
        if "calibrated_prob" in cand:
            return float(cand["calibrated_prob"])
        return float(cand.get("score", 0.0))

    def _recent_counts(self, selected_zones: Sequence[str], zone: str) -> tuple[int, int]:
        lookback = max(0, self.window_size - 1)
        recent = selected_zones[-lookback:] if lookback > 0 else []
        win_count = sum(1 for z in recent if z == zone)
        consec = 0
        for z in reversed(selected_zones):
            if z == zone:
                consec += 1
            else:
                break
        return win_count, consec

    def diversify(
        self,
        candidates: Sequence[dict[str, Any]],
        total_seats: int,
        zone_weights: Mapping[str, float] | None = None,
    ) -> DiversifiedSchedule:
        """Select up to total_seats candidates while preserving quotas and window diversity."""
        weights = dict(zone_weights or self.zone_weights)
        if not candidates or total_seats == 0:
            empty_alloc = allocate_quotas_largest_remainder(0, weights)
            return DiversifiedSchedule(
                status="EMPTY_INPUT" if not candidates else "ZERO_SEATS",
                total_seats_requested=total_seats,
                total_seats_filled=0,
                quota_allocation=empty_alloc,
                actual_zone_counts={z: 0 for z in weights},
                max_consecutive_observed=0,
                window_violations=0,
                items=(),
            )

        supply_counts: dict[str, int] = {z: 0 for z in weights}
        for cand in candidates:
            zone = str(cand.get("anneal_zone", "borosilicate_high"))
            supply_counts[zone] = supply_counts.get(zone, 0) + 1
            if zone not in weights:
                weights[zone] = 0.0

        allocation = allocate_quotas_largest_remainder(total_seats, weights, supply_caps=supply_counts)
        remaining_quota = dict(allocation.quotas)
        pool = sorted(
            [dict(c) for c in candidates],
            key=lambda c: (-self._base_score(c), str(c.get("slot_id", ""))),
        )
        used_ids: set[str] = set()
        selected_zones: list[str] = []
        items: list[DiversifiedSlotItem] = []
        violations = 0

        for pos in range(1, allocation.total_seats + 1):
            best_idx = -1
            best_tier = 99
            best_effective = -float("inf")
            best_win_count = 0
            best_consec = 0
            best_relaxed = False

            for idx, cand in enumerate(pool):
                sid = str(cand.get("slot_id", f"IDX-{idx}"))
                if sid in used_ids:
                    continue
                zone = str(cand.get("anneal_zone", "borosilicate_high"))
                has_quota = remaining_quota.get(zone, 0) > 0
                win_cnt, consec_cnt = self._recent_counts(selected_zones, zone)
                fits_window = (win_cnt < self.max_per_window) and (consec_cnt < self.max_consecutive)

                if has_quota and fits_window:
                    tier = 0
                    relaxed = False
                elif has_quota:
                    tier = 1
                    relaxed = True
                elif fits_window:
                    tier = 2
                    relaxed = False
                else:
                    tier = 3
                    relaxed = True

                base = self._base_score(cand)
                penalty = self.diversity_penalty * (win_cnt + consec_cnt)
                eff = base - penalty
                if (tier < best_tier) or (
                    tier == best_tier and (eff > best_effective or (eff == best_effective and idx < best_idx))
                ):
                    best_idx = idx
                    best_tier = tier
                    best_effective = eff
                    best_win_count = win_cnt
                    best_consec = consec_cnt
                    best_relaxed = relaxed

            if best_idx < 0:
                break
            chosen = pool[best_idx]
            sid = str(chosen["slot_id"])
            zone = str(chosen.get("anneal_zone", "borosilicate_high"))
            used_ids.add(sid)
            if remaining_quota.get(zone, 0) > 0:
                remaining_quota[zone] -= 1
            if best_relaxed:
                violations += 1
            selected_zones.append(zone)
            items.append(
                DiversifiedSlotItem(
                    position=pos,
                    slot_id=sid,
                    furnace_id=str(chosen.get("furnace_id", "UNKNOWN")),
                    anneal_zone=zone,
                    base_score=round(self._base_score(chosen), 8),
                    diversified_score=round(best_effective, 8),
                    relaxed_window=best_relaxed,
                    window_zone_count=best_win_count + 1,
                    consecutive_zone_count=best_consec + 1,
                    last_charge_min=int(chosen.get("last_charge_min", 0)),
                    window_start_min=int(chosen.get("window_start_min", 0)),
                    window_end_min=int(chosen.get("window_end_min", 60)),
                    color_pot_hue=str(chosen.get("color_pot_hue", "clear")),
                )
            )

        actual_counts: dict[str, int] = {z: 0 for z in weights}
        max_consec_obs = 0
        cur_consec = 0
        prev_z: str | None = None
        for z in selected_zones:
            actual_counts[z] = actual_counts.get(z, 0) + 1
            if z == prev_z:
                cur_consec += 1
            else:
                cur_consec = 1
                prev_z = z
            if cur_consec > max_consec_obs:
                max_consec_obs = cur_consec

        return DiversifiedSchedule(
            status="OK",
            total_seats_requested=total_seats,
            total_seats_filled=len(items),
            quota_allocation=allocation,
            actual_zone_counts=actual_counts,
            max_consecutive_observed=max_consec_obs,
            window_violations=violations,
            items=tuple(items),
        )
