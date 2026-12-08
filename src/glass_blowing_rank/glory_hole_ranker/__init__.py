"""Shifted LogSumExp and temperature-scaled Softmax furnace ranking module."""

from .contracts import (
    GloryHoleRankReport,
    RankedFurnaceCandidate,
    SoftmaxCalibrationMetrics,
)
from .service import (
    GloryHoleRankerService,
    decimal_softmax_reference,
    shifted_logsumexp_softmax,
)

__all__ = [
    "GloryHoleRankReport",
    "GloryHoleRankerService",
    "RankedFurnaceCandidate",
    "SoftmaxCalibrationMetrics",
    "decimal_softmax_reference",
    "shifted_logsumexp_softmax",
]
