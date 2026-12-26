"""Optional GPU worker plugin hooks (disabled by default in CPU-first deployments; requires explicit compute approval)."""
from __future__ import annotations


def gpu_compute_policy() -> dict[str, object]:
    return {
        "cpu_first_default": True,
        "requires_human_compute_approval": True,
        "autonomous_synthesis_or_wetlab_execution": False,
    }
