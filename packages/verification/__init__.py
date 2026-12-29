"""`entermol.verification` — Offline TRACE Certificate Replay, Theorem Scope & Source Verification
Provenance, and Physical Dimensional Consistency Auditing (`ENTER-MOL-Λ7`, Section 9.1).
"""
from __future__ import annotations

from entermol.verification.certificate_replay import verify_trace_certificate_offline
from entermol.verification.dimensional_consistency import (
    audit_dimensional_comparison,
    audit_emc04a_thermal_variance_dimension,
)
from entermol.verification.theorem_scope import (
    audit_crosswalk_transfer_scope,
    compare_verification_provenance,
)

__all__ = [
    "audit_crosswalk_transfer_scope",
    "audit_dimensional_comparison",
    "audit_emc04a_thermal_variance_dimension",
    "compare_verification_provenance",
    "verify_trace_certificate_offline",
]
