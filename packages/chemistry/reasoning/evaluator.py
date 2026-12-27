"""Verifiable Answer Accounting & Reasoning Decomposition for Chemical Reasoning Models
(ether0, Mol-R1, Chem-R) implementing EQ-0111, EQ-0112, and SEP-024..SEP-027."""
from __future__ import annotations

from dataclasses import dataclass, field

from entermol.chemistry.descriptors.calculator import analyze_molecule
from entermol.core.provenance.envelope import Flag, Provenance, Result, compute_sha256
from entermol.core.schemas.lifted import Lifted, MissingReason

RLVR_BENCHMARK_CATEGORIES: tuple[str, ...] = (
    "published_chemistry_qa",
    "unit_conversion",
    "scientific_terminology",
    "formula_interpretation",
    "molecular_record_parsing",
    "literature_attribution",
    "numerical_consistency",
    "insufficient_evidence_recognition",
    "prediction_vs_measurement_distinction",
)


@dataclass(frozen=True)
class ReasoningResponseDecomposition:
    item_id: str
    final_answer: str | None
    structured_reported_output: dict[str, object] = field(default_factory=dict)
    referenced_scientific_facts: tuple[str, ...] = ()
    numerical_assertions: tuple[str, ...] = ()
    declared_assumptions: tuple[str, ...] = ()
    verification_outcomes: dict[str, bool] = field(default_factory=dict)
    unsupported_assertions: tuple[str, ...] = ()
    narrative_treated_as_proof: bool = False


@dataclass(frozen=True)
class ReasoningBenchmarkItem:
    item_id: str
    category: str
    expected_formula_or_answer: str | None
    supplied_answer: str | None
    expects_smiles: bool = False
    externally_verified_correct: bool = False
    audited_claim_count: int = 0
    unsupported_claim_count: int = 0


def decompose_reasoning_response(
    item_id: str,
    raw_trace: str,
    final_answer: str | None,
    registered_fact_ids: set[str] | None = None,
    cited_fact_ids: list[str] | None = None,
    declared_assumptions: list[str] | None = None,
) -> ReasoningResponseDecomposition:
    reg = registered_fact_ids or set()
    cited = cited_fact_ids or []
    supported_refs = tuple(fid for fid in cited if fid in reg)
    unsupported = list(f"UNREGISTERED_FACT:{fid}" for fid in cited if fid not in reg)

    smiles_valid = False
    formula = None
    if final_answer:
        try:
            mol = analyze_molecule(final_answer).value
            smiles_valid = True
            formula = mol.molecular_formula
        except ValueError:
            smiles_valid = False

    if raw_trace and not supported_refs:
        unsupported.append("UNVERIFIED_CHAIN_OF_THOUGHT_ASSERTION")

    return ReasoningResponseDecomposition(
        item_id=item_id,
        final_answer=final_answer,
        structured_reported_output={"smiles_syntactically_valid": smiles_valid, "molecular_formula": formula},
        referenced_scientific_facts=supported_refs,
        numerical_assertions=(),
        declared_assumptions=tuple(declared_assumptions or []),
        verification_outcomes={"smiles_syntactically_valid": smiles_valid, "has_registered_citations": bool(supported_refs)},
        unsupported_assertions=tuple(unsupported),
        narrative_treated_as_proof=False,
    )


def evaluate_verifiable_reasoning_benchmark(
    items: list[ReasoningBenchmarkItem],
    model_id: str = "MODEL-ETHER0-24B",
) -> Result[dict[str, object]]:
    """Compute EQ-0111 & EQ-0112 without zero-imputing zero-denominator ratios."""
    n_eligible = len(items)
    if n_eligible == 0:
        miss = Lifted.missing(MissingReason.MISSING_DENOMINATOR, "Zero eligible benchmark items.")
        payload: dict[str, object] = {
            "model_id": model_id,
            "n_eligible": 0,
            "verified_accuracy": miss.to_dict(),
            "coverage": miss.to_dict(),
            "invalid_rate": miss.to_dict(),
            "unsupported_claim_rate": miss.to_dict(),
            "applicable_rules": ["SEP-024", "SEP-025", "SEP-026", "SEP-027"],
        }
        return Result(
            value=payload,
            provenance=Provenance(engine="RLVRReasoningEvaluator", engine_version="0.2.0"),
        )

    n_answered = 0
    n_invalid = 0
    n_correct_verified = 0
    total_audited_claims = 0
    total_unsupported_claims = 0

    for item in items:
        total_audited_claims += max(item.audited_claim_count, 0)
        total_unsupported_claims += max(item.unsupported_claim_count, 0)

        if item.supplied_answer is None or not item.supplied_answer.strip():
            continue
        n_answered += 1

        is_valid = True
        if item.expects_smiles:
            try:
                mol = analyze_molecule(item.supplied_answer.strip()).value
                if item.expected_formula_or_answer and mol.molecular_formula != item.expected_formula_or_answer:
                    is_valid = True  # valid SMILES, wrong formula
            except ValueError:
                is_valid = False
                n_invalid += 1

        if is_valid and item.externally_verified_correct:
            n_correct_verified += 1

    acc = Lifted.of(round(n_correct_verified / n_eligible, 6))
    cov = Lifted.of(round(n_answered / n_eligible, 6))
    inv = Lifted.of(round(n_invalid / n_eligible, 6))
    if total_audited_claims <= 0:
        unsup: Lifted[float] = Lifted.missing(
            MissingReason.MISSING_DENOMINATOR,
            "Zero audited reasoning claims supplied.",
        )
    else:
        unsup = Lifted.of(round(total_unsupported_claims / total_audited_claims, 6))

    payload = {
        "model_id": model_id,
        "n_eligible": n_eligible,
        "n_answered": n_answered,
        "n_invalid": n_invalid,
        "n_correct_verified": n_correct_verified,
        "verified_accuracy": acc.to_dict(),
        "coverage": cov.to_dict(),
        "invalid_rate": inv.to_dict(),
        "unsupported_claim_rate": unsup.to_dict(),
        "applicable_rules": ["SEP-024", "SEP-025", "SEP-026", "SEP-027"],
    }
    return Result(
        value=payload,
        provenance=Provenance(
            engine="RLVRReasoningEvaluator",
            engine_version="0.2.0",
            input_sha256=compute_sha256([i.item_id for i in items]),
            source_ids=(model_id,),
        ),
        flags=(
            Flag(
                "SEP_024_026_ACTIVE",
                "SEPARATION_NOTICE",
                "RLVR constraint satisfaction and valid SMILES remain separated from empirical synthesis or biological truth.",
            ),
        ),
    )
