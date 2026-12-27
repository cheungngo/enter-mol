"""Conditional Scientific Bridge Contracts (EQ-0116) inspired by enter.grok.me emergence bridges.

Prevents silent cross-layer leaps across:
  Structure -> Energy -> Affinity -> Biological activity -> Cellular response -> Therapeutic effectiveness.
"""
from __future__ import annotations

from dataclasses import dataclass

from entermol.core.entities.models import ConditionalBridgeContract
from entermol.core.provenance.envelope import Flag, Provenance, Result, compute_sha256


@dataclass(frozen=True)
class BridgeEvaluationReport:
    bridge_id: str
    source_claim_type: str
    destination_claim_type: str
    host_id: str
    status: str  # "BLOCKED" | "UNRESOLVED" | "CONDITIONS_MET_PENDING_REVIEW" | "ADMITTED_WITHIN_SCOPE"
    satisfied: tuple[str, ...]
    missing: tuple[str, ...]
    failed: tuple[str, ...]
    active_falsifiers: tuple[str, ...]
    limitations: tuple[str, ...]
    bar_increment: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "bridge_id": self.bridge_id,
            "source_claim_type": self.source_claim_type,
            "destination_claim_type": self.destination_claim_type,
            "host_id": self.host_id,
            "status": self.status,
            "satisfied": list(self.satisfied),
            "missing": list(self.missing),
            "failed": list(self.failed),
            "active_falsifiers": list(self.active_falsifiers),
            "limitations": list(self.limitations),
            "bar_increment": self.bar_increment,
        }


def evaluate_bridge(
    bridge: ConditionalBridgeContract,
    requirement_overrides: dict[str, str] | None = None,
) -> Result[BridgeEvaluationReport]:
    """Evaluate formal bridge B = (A, Z, H, P, W, F) without promoting open problem bars."""
    overrides = requirement_overrides or {}
    satisfied: list[str] = []
    missing: list[str] = []
    failed: list[str] = []

    for req in bridge.requirements:
        eff_status = overrides.get(req.id, req.status)
        if eff_status == "SATISFIED":
            satisfied.append(req.id)
        elif eff_status == "UNKNOWN":
            missing.append(req.id)
        else:
            failed.append(req.id)

    if bridge.falsifier_ids or failed:
        status = "BLOCKED"
    elif missing:
        status = "UNRESOLVED"
    elif not bridge.independent_review:
        status = "CONDITIONS_MET_PENDING_REVIEW"
    else:
        status = "ADMITTED_WITHIN_SCOPE"

    rep = BridgeEvaluationReport(
        bridge_id=bridge.id,
        source_claim_type=bridge.source_claim_type,
        destination_claim_type=bridge.destination_claim_type,
        host_id=bridge.host_id,
        status=status,
        satisfied=tuple(satisfied),
        missing=tuple(missing),
        failed=tuple(failed),
        active_falsifiers=tuple(bridge.falsifier_ids),
        limitations=tuple(bridge.explicitly_refused),
        bar_increment=0,
    )
    flags: list[Flag] = []
    if status != "ADMITTED_WITHIN_SCOPE":
        flags.append(
            Flag(
                "BRIDGE_NOT_ADMITTED",
                "SEPARATION_NOTICE",
                f"Bridge {bridge.id} ({bridge.source_claim_type} -> {bridge.destination_claim_type}) is {status}.",
            )
        )
    return Result(
        value=rep,
        provenance=Provenance(
            engine="ConditionalBridgeEvaluator",
            engine_version="0.2.0",
            input_sha256=compute_sha256(bridge.model_dump()),
            source_ids=tuple(bridge.witness_ids),
        ),
        flags=tuple(flags),
    )
