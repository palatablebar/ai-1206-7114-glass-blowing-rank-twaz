"""Single-pass Welford online statistics and variance-stabilized normalization."""

from __future__ import annotations

import decimal
import math
from typing import Any, Iterable, Sequence

from .contracts import (
    NormalizedSlotFeatures,
    WelfordBatchReport,
    WelfordFeatureStats,
)


def compute_decimal_reference_stats(
    values: Sequence[float],
    eps: float = 1e-8,
    precision: int = 60,
) -> tuple[float, float, float]:
    """High-precision Decimal reference oracle for mean, variance, and std_dev."""
    if not values:
        return 0.0, 0.0, math.sqrt(eps)
    with decimal.localcontext() as ctx:
        ctx.prec = precision
        dec_vals = [decimal.Decimal(str(v)) for v in values]
        n = decimal.Decimal(len(dec_vals))
        mean_d = sum(dec_vals) / n
        m2_d = sum((x - mean_d) * (x - mean_d) for x in dec_vals)
        var_d = m2_d / n
        std_d = (var_d + decimal.Decimal(str(eps))).sqrt()
        return float(mean_d), float(var_d), float(std_d)


class WelfordAccumulator:
    """Numerically stable single-pass accumulator with parallel Chan merge."""

    def __init__(self, feature_name: str, eps: float = 1e-8) -> None:
        if eps <= 0.0 or not math.isfinite(eps):
            raise ValueError(f"eps must be positive finite, got {eps}")
        self.feature_name = feature_name
        self.eps = float(eps)
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.min_value = math.inf
        self.max_value = -math.inf

    def update(self, value: float) -> None:
        """Incorporate a single finite observation via Welford recurrence."""
        x = float(value)
        if not math.isfinite(x):
            raise ValueError(f"Non-finite observation for {self.feature_name}: {value}")
        self.count += 1
        delta = x - self.mean
        self.mean += delta / self.count
        delta2 = x - self.mean
        self.m2 += delta * delta2
        if x < self.min_value:
            self.min_value = x
        if x > self.max_value:
            self.max_value = x

    def update_many(self, values: Iterable[float]) -> None:
        """Update accumulator over an iterable of observations."""
        for v in values:
            self.update(v)

    def merge(self, other: WelfordAccumulator) -> WelfordAccumulator:
        """Combine two independent Welford accumulators without cancellation."""
        if other.count == 0:
            return self
        if self.count == 0:
            self.count = other.count
            self.mean = other.mean
            self.m2 = other.m2
            self.min_value = other.min_value
            self.max_value = other.max_value
            return self
        total = self.count + other.count
        delta = other.mean - self.mean
        new_mean = self.mean + delta * (other.count / total)
        new_m2 = self.m2 + other.m2 + (delta * delta) * (self.count * other.count / total)
        self.count = total
        self.mean = new_mean
        self.m2 = max(0.0, new_m2)
        self.min_value = min(self.min_value, other.min_value)
        self.max_value = max(self.max_value, other.max_value)
        return self

    def finalize(self) -> WelfordFeatureStats:
        """Compute clamped variance and stabilized standard deviation sqrt(var + eps)."""
        if self.count == 0:
            return WelfordFeatureStats(
                feature_name=self.feature_name,
                count=0,
                mean=0.0,
                variance=0.0,
                sample_variance=0.0,
                std_dev=math.sqrt(self.eps),
                min_value=0.0,
                max_value=0.0,
                eps=self.eps,
                is_constant=True,
            )
        pop_var = max(0.0, self.m2 / self.count)
        sample_var = max(0.0, self.m2 / (self.count - 1)) if self.count > 1 else 0.0
        std_dev = math.sqrt(pop_var + self.eps)
        is_const = (self.max_value == self.min_value) or (pop_var <= 1e-18)
        return WelfordFeatureStats(
            feature_name=self.feature_name,
            count=self.count,
            mean=self.mean,
            variance=pop_var,
            sample_variance=sample_var,
            std_dev=std_dev,
            min_value=self.min_value,
            max_value=self.max_value,
            eps=self.eps,
            is_constant=is_const,
        )


class AnnealWelfordNormService:
    """Standardizes furnace telemetry vectors across candidate slots."""

    DEFAULT_FEATURES: tuple[str, ...] = (
        "thermal_stability",
        "residual_heat_kj",
        "crucible_temp_c",
        "glory_hole_temp_c",
    )

    def __init__(self, eps: float = 1e-8, z_clip: float = 6.0) -> None:
        if eps <= 0.0 or not math.isfinite(eps):
            raise ValueError(f"welford_eps must be positive finite, got {eps}")
        if z_clip <= 0.0 or not math.isfinite(z_clip):
            raise ValueError(f"z_clip must be positive finite, got {z_clip}")
        self.eps = float(eps)
        self.z_clip = float(z_clip)

    def normalize_batch(
        self,
        candidates: Sequence[dict[str, Any]],
        feature_names: Sequence[str] | None = None,
    ) -> WelfordBatchReport:
        """Compute Welford feature statistics and return stabilized z-scores and RMS norm."""
        cols = tuple(feature_names) if feature_names else self.DEFAULT_FEATURES
        if not candidates:
            empty_stats = {
                col: WelfordAccumulator(col, eps=self.eps).finalize()
                for col in cols
            }
            return WelfordBatchReport(
                status="EMPTY_TELEMETRY",
                eps=self.eps,
                feature_stats=empty_stats,
                normalized_rows=(),
            )

        accumulators = {col: WelfordAccumulator(col, eps=self.eps) for col in cols}
        extracted_rows: list[tuple[str, dict[str, float]]] = []
        for idx, cand in enumerate(candidates):
            slot_id = str(cand.get("slot_id") or f"SLOT-{idx}")
            row_vals: dict[str, float] = {}
            for col in cols:
                val = float(cand[col])
                if not math.isfinite(val):
                    raise ValueError(f"Candidate {slot_id} has non-finite {col}: {cand[col]}")
                row_vals[col] = val
                accumulators[col].update(val)
            extracted_rows.append((slot_id, row_vals))

        stats_map = {col: acc.finalize() for col, acc in accumulators.items()}
        normalized_rows: list[NormalizedSlotFeatures] = []
        for slot_id, row_vals in extracted_rows:
            z_scores: dict[str, float] = {}
            clipped: dict[str, bool] = {}
            sq_sum = 0.0
            for col in cols:
                st = stats_map[col]
                if st.is_constant:
                    z = 0.0
                else:
                    z = (row_vals[col] - st.mean) / st.std_dev
                was_clipped = False
                if z > self.z_clip:
                    z = self.z_clip
                    was_clipped = True
                elif z < -self.z_clip:
                    z = -self.z_clip
                    was_clipped = True
                z_scores[col] = round(z, 10)
                clipped[col] = was_clipped
                sq_sum += z * z
            rms = math.sqrt((sq_sum / max(1, len(cols))) + self.eps)
            normalized_rows.append(
                NormalizedSlotFeatures(
                    slot_id=slot_id,
                    z_scores=z_scores,
                    rms_norm=round(rms, 10),
                    clipped_flags=clipped,
                )
            )

        return WelfordBatchReport(
            status="OK",
            eps=self.eps,
            feature_stats=stats_map,
            normalized_rows=tuple(normalized_rows),
        )

    def normalize_series(self, series: Sequence[float], feature_name: str = "kiln_temp") -> tuple[WelfordFeatureStats, list[float]]:
        """Normalize a standalone 1D telemetry sequence via Welford reduction."""
        acc = WelfordAccumulator(feature_name, eps=self.eps)
        acc.update_many(series)
        stats = acc.finalize()
        if not series:
            return stats, []
        if stats.is_constant:
            return stats, [0.0 for _ in series]
        return stats, [(float(x) - stats.mean) / stats.std_dev for x in series]
