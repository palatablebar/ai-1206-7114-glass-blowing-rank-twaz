"""Annealing color-zone sliding-window diversification and Hamilton quota allocation."""

from .contracts import (
    DiversifiedSchedule,
    DiversifiedSlotItem,
    QuotaAllocationResult,
)
from .service import (
    ColorZoneDivMixService,
    allocate_quotas_largest_remainder,
)

__all__ = [
    "ColorZoneDivMixService",
    "DiversifiedSchedule",
    "DiversifiedSlotItem",
    "QuotaAllocationResult",
    "allocate_quotas_largest_remainder",
]
