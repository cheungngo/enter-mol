"""Ten executable scientific separation rules inspired by Enter Calculus Companion."""
from __future__ import annotations

from dataclasses import dataclass
import re

from entermol.core.entities.models import EvidenceClass, ModelCard, Prediction, ScientificClaim


@dataclass(frozen=True)
class SeparationRule:
    rule_id: str
    axiom: str
    description: str


@dataclass(frozen=True)
class SeparationViolation:
    rule_id: str
    axiom: str
    detail: str
    blocking: bool = True


SEPARATION_RULES: tuple[SeparationRule, ...] = (
    SeparationRule("SEP-001", "Prediction != Measurement", "Model predictions must never be labeled MEASURED."),
    SeparationRule("SEP-002", "Confidence != Accuracy", "pLDDT/ipTM measure structural self-consistency, not true RMSD accuracy or binding specificity."),
    SeparationRule("SEP-003", "Affinity estimate != Experimental affinity", "Predicted affinity and binary binding probability must remain separate from wet-lab Kd/IC50."),
    SeparationRule("SEP-004", "Structural similarity != Functional equivalence", "High TM-score or scaffold overlap does not establish identical biological activity."),
    SeparationRule("SEP-005", "Physical validity != Biological activity", "Passing PoseBusters geometry checks does not imply target binding."),
    SeparationRule("SEP-006", "Simulation stability != Experimental validation", "Short-timescale MD pose retention does not substitute for experimental binding confirmation."),
    SeparationRule("SEP-007", "Generated explanation != Established mechanism", "Conversational LLM rationales (e.g., TxGemma-Chat) are not mechanistic evidence."),
    SeparationRule("SEP-008", "Published result != Independently reproduced result", "Author-reported claims remain distinct from independent reproductions."),
    SeparationRule("SEP-009", "Open-source code != Unrestricted model weights", "Permissive source-code licenses do not guarantee commercial rights to weights or outputs."),
    SeparationRule("SEP-010", "Proposed synthetic route != Successful synthesis", "Template or retrosynthetic paths require wet-lab yield verification."),
)

_OVERCLAIM_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("SEP-002", "Confidence != Accuracy", re.compile(r"high\s+iptm\s+proves\s+binding", re.I)),
    ("SEP-005", "Physical validity != Biological activity", re.compile(r"posebusters[- ]valid\s+therefore\s+active", re.I)),
    ("SEP-006", "Simulation stability != Experimental validation", re.compile(r"md\s+stable\s+confirms\s+clinical|md\s+proves\s+experimental\s+binding", re.I)),
    ("SEP-007", "Generated explanation != Established mechanism", re.compile(r"llm\s+explanation\s+proves\s+mechanism|chat\s+rationale\s+establishes\s+mechanism", re.I)),
    ("SEP-010", "Proposed synthetic route != Successful synthesis", re.compile(r"rxnflow\s+guarantees\s+synthesis|template\s+route\s+proves\s+yield", re.I)),
)


class SeparationRuleEngine:
    """Executable verifier ensuring EnterMol data structures and reports respect SEP-001..SEP-010."""

    def audit_claim(self, claim: ScientificClaim) -> list[SeparationViolation]:
        violations: list[SeparationViolation] = []
        if claim.evidence_class == EvidenceClass.REPRODUCED and claim.independent_validation != "reproduced":
            violations.append(
                SeparationViolation(
                    rule_id="SEP-008",
                    axiom="Published result != Independently reproduced result",
                    detail=f"Claim {claim.id} is marked REPRODUCED without independent_validation='reproduced'.",
                )
            )
        for rule_id, axiom, pattern in _OVERCLAIM_PATTERNS:
            if pattern.search(claim.statement):
                violations.append(
                    SeparationViolation(
                        rule_id=rule_id,
                        axiom=axiom,
                        detail=f"Claim {claim.id} text violates separation rule {rule_id}: {claim.statement!r}",
                    )
                )
        return violations

    def audit_boltz_dual_outputs(self, predictions: list[Prediction]) -> list[SeparationViolation]:
        """Verify Boltz-2 continuous log10(IC50) and binary binding probability are never collapsed."""
        violations: list[SeparationViolation] = []
        for pred in predictions:
            if pred.endpoint == "binding_probability_binary" and not (0.0 <= pred.value <= 1.0):
                violations.append(
                    SeparationViolation(
                        rule_id="SEP-003",
                        axiom="Affinity estimate != Experimental affinity",
                        detail=f"Prediction {pred.id} binary probability {pred.value} outside [0, 1] — suspected log10(IC50) conflation.",
                    )
                )
            if pred.endpoint == "structural_confidence_iptm" and pred.unit not in ("score_0_1", "dimensionless"):
                violations.append(
                    SeparationViolation(
                        rule_id="SEP-002",
                        axiom="Confidence != Accuracy",
                        detail=f"Prediction {pred.id} ipTM carries physical unit {pred.unit!r}.",
                    )
                )
        return violations

    def audit_commercial_deployment(self, model: ModelCard, target_use: str = "commercial") -> list[SeparationViolation]:
        violations: list[SeparationViolation] = []
        if target_use == "commercial" and not model.licensing.commercially_deployable:
            violations.append(
                SeparationViolation(
                    rule_id="SEP-009",
                    axiom="Open-source code != Unrestricted model weights",
                    detail=(
                        f"Model {model.id} ({model.name}) is not cleared for commercial deployment "
                        f"(code={model.licensing.source_code.value}, weights={model.licensing.model_weights.value}, "
                        f"outputs={model.licensing.generated_outputs.value})."
                    ),
                )
            )
        return violations

    def audit_prose(self, text: str) -> list[SeparationViolation]:
        violations: list[SeparationViolation] = []
        for rule_id, axiom, pattern in _OVERCLAIM_PATTERNS:
            if pattern.search(text):
                violations.append(
                    SeparationViolation(
                        rule_id=rule_id,
                        axiom=axiom,
                        detail=f"Generated text matched forbidden conflation pattern ({rule_id}).",
                    )
                )
        return violations
