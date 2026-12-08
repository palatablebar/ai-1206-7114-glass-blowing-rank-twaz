"""Online Welford variance reduction and furnace telemetry normalization."""

from .contracts import (
    NormalizedSlotFeatures,
    WelfordBatchReport,
    WelfordFeatureStats,
)
from .service import (
    AnnealWelfordNormService,
    WelfordAccumulator,
    compute_decimal_reference_stats,
)

__all__ = [
    "AnnealWelfordNormService",
    "NormalizedSlotFeatures",
    "WelfordAccumulator",
    "WelfordBatchReport",
    "WelfordFeatureStats",
    "compute_decimal_reference_stats",
]
