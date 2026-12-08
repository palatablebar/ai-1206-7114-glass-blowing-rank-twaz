"""Half-open skimming window gate and batch-invariant residual-heat decay reranker."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Sequence

from .contracts import (
    BatchRerankItemResult,
    BlockedSkimmingSlot,
    InvalidMaintenanceWindow,
    RerankedFurnaceSlot,
    SkimmingRerankReport,
    SkimmingWindow,
)


def half_open_overlaps(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    """Return True iff half-open intervals [a_start, a_end) and [b_start, b_end) overlap."""
    if a_end <= a_start or b_end <= b_start:
        return False
    return a_start < b_end and b_start < a_end


def half_open_overlap_minutes(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    """Exact overlap length in minutes for two valid half-open intervals."""
    if not half_open_overlaps(a_start, a_end, b_start, b_end):
        return 0
    return min(a_end, b_end) - max(a_start, b_start)


class SkimmingAgeRerankService:
    """Filters skimming maintenance windows and applies batch-invariant age decay."""

    def __init__(
        self,
        config_hash: str = "default-unsealed",
        decay_lambda: float = 0.008,
        decay_alpha: float = 0.35,
        min_skim_buffer_min: int = 5,
    ) -> None:
        if decay_lambda < 0.0 or not math.isfinite(decay_lambda):
            raise ValueError(f"decay_lambda must be >= 0, got {decay_lambda}")
        if not (0.0 <= decay_alpha <= 1.0):
            raise ValueError(f"decay_alpha must be in [0, 1], got {decay_alpha}")
        self.active_config_hash = str(config_hash)
        self.decay_lambda = float(decay_lambda)
        self.decay_alpha = float(decay_alpha)
        self.min_skim_buffer_min = int(min_skim_buffer_min)
        self._cache: dict[tuple[str, str], SkimmingRerankReport] = {}
        self.cache_hits = 0
        self.cache_misses = 0
        self.invalidations = 0

    def invalidate_for_config(
        self,
        new_config_hash: str,
        decay_lambda: float | None = None,
        decay_alpha: float | None = None,
        min_skim_buffer_min: int | None = None,
    ) -> int:
        """Evict cached rerank outputs and rebind to the newly published config_hash."""
        evicted = len(self._cache)
        self._cache.clear()
        self.invalidations += 1
        self.active_config_hash = str(new_config_hash)
        if decay_lambda is not None:
            if decay_lambda < 0.0 or not math.isfinite(decay_lambda):
                raise ValueError(f"Invalid decay_lambda: {decay_lambda}")
            self.decay_lambda = float(decay_lambda)
        if decay_alpha is not None:
            if not (0.0 <= decay_alpha <= 1.0):
                raise ValueError(f"Invalid decay_alpha: {decay_alpha}")
            self.decay_alpha = float(decay_alpha)
        if min_skim_buffer_min is not None:
            self.min_skim_buffer_min = int(min_skim_buffer_min)
        return evicted

    def cache_stats(self) -> dict[str, Any]:
        """Return cache telemetry for invalidation audits."""
        return {
            "active_config_hash": self.active_config_hash,
            "entries": len(self._cache),
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "invalidations": self.invalidations,
        }

    def _partition_windows(
        self, raw_windows: Sequence[dict[str, Any] | SkimmingWindow]
    ) -> tuple[list[SkimmingWindow], list[InvalidMaintenanceWindow]]:
        valid: list[SkimmingWindow] = []
        invalid: list[InvalidMaintenanceWindow] = []
        for idx, win in enumerate(raw_windows):
            if isinstance(win, SkimmingWindow):
                w = win
            else:
                w = SkimmingWindow(
                    window_id=str(win.get("window_id") or f"WIN-{idx}"),
                    furnace_id=str(win.get("furnace_id", "")),
                    start_min=int(win["start_min"]),
                    end_min=int(win["end_min"]),
                    operation=str(win.get("operation", "slag_skimming")),
                )
            if w.end_min == w.start_min:
                invalid.append(
                    InvalidMaintenanceWindow(
                        w.window_id, w.furnace_id, w.start_min, w.end_min, "ZERO_LENGTH_WINDOW"
                    )
                )
            elif w.end_min < w.start_min:
                invalid.append(
                    InvalidMaintenanceWindow(
                        w.window_id, w.furnace_id, w.start_min, w.end_min, "INVERTED_WINDOW"
                    )
                )
            else:
                valid.append(w)
        return valid, invalid

    def _base_score(self, cand: dict[str, Any]) -> float:
        if "diversified_score" in cand:
            return float(cand["diversified_score"])
        if "utility_logit" in cand:
            return float(cand["utility_logit"])
        return float(cand.get("base_score", cand.get("score", 0.0)))

    def _fingerprint(
        self,
        candidates: Sequence[dict[str, Any]],
        windows: Sequence[dict[str, Any] | SkimmingWindow],
        reference_time_min: int,
    ) -> str:
        norm_wins = [
            w.to_dict() if isinstance(w, SkimmingWindow) else w for w in windows
        ]
        payload = {
            "lambda": self.decay_lambda,
            "alpha": self.decay_alpha,
            "buffer": self.min_skim_buffer_min,
            "ref_time": reference_time_min,
            "candidates": list(candidates),
            "windows": norm_wins,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    def _score_valid_slot(
        self,
        cand: dict[str, Any],
        valid_windows: Sequence[SkimmingWindow],
        reference_time_min: int,
    ) -> RerankedFurnaceSlot | BlockedSkimmingSlot:
        slot_id = str(cand["slot_id"])
        furnace_id = str(cand.get("furnace_id", "UNKNOWN"))
        slot_start = int(cand.get("window_start_min", reference_time_min))
        slot_end = int(cand.get("window_end_min", slot_start + 60))

        for win in valid_windows:
            if win.furnace_id == furnace_id and half_open_overlaps(
                slot_start, slot_end, win.start_min, win.end_min
            ):
                overlap_min = half_open_overlap_minutes(
                    slot_start, slot_end, win.start_min, win.end_min
                )
                return BlockedSkimmingSlot(
                    slot_id=slot_id,
                    furnace_id=furnace_id,
                    slot_window=(slot_start, slot_end),
                    conflict_window_id=win.window_id,
                    conflict_interval=(win.start_min, win.end_min),
                    overlap_minutes=overlap_min,
                )

        future_gaps = [
            win.start_min - slot_end
            for win in valid_windows
            if win.furnace_id == furnace_id and win.start_min >= slot_end
        ]
        next_skim = min(future_gaps) if future_gaps else None
        last_charge = int(cand.get("last_charge_min", reference_time_min))
        age_minutes = float(max(0, reference_time_min - last_charge))
        decay_factor = math.exp(-self.decay_lambda * age_minutes)
        base = self._base_score(cand)

        if base >= 0.0:
            decayed = base * (self.decay_alpha + (1.0 - self.decay_alpha) * decay_factor)
        else:
            decayed = base / max(1e-6, self.decay_alpha + (1.0 - self.decay_alpha) * decay_factor)

        if next_skim is not None and next_skim < self.min_skim_buffer_min:
            decayed -= 0.15 * float(self.min_skim_buffer_min - next_skim)

        return RerankedFurnaceSlot(
            rank=0,
            slot_id=slot_id,
            furnace_id=furnace_id,
            anneal_zone=str(cand.get("anneal_zone", "borosilicate_high")),
            base_score=base,
            age_minutes=age_minutes,
            decay_factor=decay_factor,
            minutes_to_next_skim=next_skim,
            final_score=decayed,
        )

    def rerank(
        self,
        candidates: Sequence[dict[str, Any]],
        maintenance_windows: Sequence[dict[str, Any] | SkimmingWindow],
        reference_time_min: int,
    ) -> SkimmingRerankReport:
        """Filter skimming overlaps and rerank surviving slots for a single request."""
        fp = self._fingerprint(candidates, maintenance_windows, reference_time_min)
        cache_key = (self.active_config_hash, fp)
        cached = self._cache.get(cache_key)
        if cached is not None:
            self.cache_hits += 1
            return SkimmingRerankReport(
                status=cached.status,
                config_hash=cached.config_hash,
                cache_hit=True,
                surviving_slots=cached.surviving_slots,
                blocked_slots=cached.blocked_slots,
                invalid_windows=cached.invalid_windows,
            )

        self.cache_misses += 1
        valid_wins, invalid_wins = self._partition_windows(maintenance_windows)
        surviving_raw: list[RerankedFurnaceSlot] = []
        blocked: list[BlockedSkimmingSlot] = []

        for cand in candidates:
            outcome = self._score_valid_slot(cand, valid_wins, reference_time_min)
            if isinstance(outcome, BlockedSkimmingSlot):
                blocked.append(outcome)
            else:
                surviving_raw.append(outcome)

        surviving_raw.sort(key=lambda s: (-s.final_score, s.slot_id))
        surviving = tuple(
            RerankedFurnaceSlot(
                rank=pos,
                slot_id=item.slot_id,
                furnace_id=item.furnace_id,
                anneal_zone=item.anneal_zone,
                base_score=item.base_score,
                age_minutes=item.age_minutes,
                decay_factor=item.decay_factor,
                minutes_to_next_skim=item.minutes_to_next_skim,
                final_score=item.final_score,
            )
            for pos, item in enumerate(surviving_raw, start=1)
        )

        if not candidates:
            status = "EMPTY_CANDIDATES"
        elif not surviving:
            status = "ALL_BLOCKED_BY_SKIMMING"
        else:
            status = "OK"

        report = SkimmingRerankReport(
            status=status,
            config_hash=self.active_config_hash,
            cache_hit=False,
            surviving_slots=surviving,
            blocked_slots=tuple(blocked),
            invalid_windows=tuple(invalid_wins),
        )
        self._cache[cache_key] = report
        return report

    def rerank_batch(
        self,
        batch_requests: Sequence[tuple[Sequence[dict[str, Any]], int]],
        maintenance_windows: Sequence[dict[str, Any] | SkimmingWindow],
    ) -> list[BatchRerankItemResult]:
        """Execute padded mixed-length batch reranking with strict per-row mask isolation."""
        if not batch_requests:
            return []
        max_len = max(len(cands) for cands, _ in batch_requests)
        padded_width = max(1, max_len)
        valid_wins, invalid_wins = self._partition_windows(maintenance_windows)

        # Pad shorter rows explicitly with sentinel slots and a parallel boolean valid_mask.
        padded_slots: list[list[dict[str, Any] | None]] = []
        valid_mask: list[list[bool]] = []
        ref_times: list[int] = []
        orig_lengths: list[int] = []
        for cands, ref_t in batch_requests:
            orig_lengths.append(len(cands))
            ref_times.append(int(ref_t))
            row: list[dict[str, Any] | None] = [dict(c) for c in cands]
            mask: list[bool] = [True] * len(cands)
            pad_needed = padded_width - len(cands)
            if pad_needed > 0:
                row.extend([None] * pad_needed)
                mask.extend([False] * pad_needed)
            padded_slots.append(row)
            valid_mask.append(mask)

        results: list[BatchRerankItemResult] = []
        for b_idx in range(len(batch_requests)):
            row = padded_slots[b_idx]
            mask = valid_mask[b_idx]
            ref_t = ref_times[b_idx]
            surviving_raw: list[RerankedFurnaceSlot] = []
            blocked: list[BlockedSkimmingSlot] = []
            for col_idx in range(padded_width):
                if not mask[col_idx] or row[col_idx] is None:
                    continue
                outcome = self._score_valid_slot(row[col_idx], valid_wins, ref_t)  # type: ignore[arg-type]
                if isinstance(outcome, BlockedSkimmingSlot):
                    blocked.append(outcome)
                else:
                    surviving_raw.append(outcome)

            surviving_raw.sort(key=lambda s: (-s.final_score, s.slot_id))
            surviving = tuple(
                RerankedFurnaceSlot(
                    rank=pos,
                    slot_id=item.slot_id,
                    furnace_id=item.furnace_id,
                    anneal_zone=item.anneal_zone,
                    base_score=item.base_score,
                    age_minutes=item.age_minutes,
                    decay_factor=item.decay_factor,
                    minutes_to_next_skim=item.minutes_to_next_skim,
                    final_score=item.final_score,
                )
                for pos, item in enumerate(surviving_raw, start=1)
            )
            orig_len = orig_lengths[b_idx]
            status = "EMPTY_CANDIDATES" if orig_len == 0 else ("ALL_BLOCKED_BY_SKIMMING" if not surviving else "OK")
            report = SkimmingRerankReport(
                status=status,
                config_hash=self.active_config_hash,
                cache_hit=False,
                surviving_slots=surviving,
                blocked_slots=tuple(blocked),
                invalid_windows=tuple(invalid_wins),
            )
            results.append(
                BatchRerankItemResult(
                    batch_index=b_idx,
                    original_length=orig_len,
                    padded_width=padded_width,
                    report=report,
                )
            )
        return results
